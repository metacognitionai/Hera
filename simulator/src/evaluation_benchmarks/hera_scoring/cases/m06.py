"""M06 - The Cold One (repository M06_cold_one).

Entities: the seven storage items from the episode's ``instantiation.roles`` (BEER_FRIDGE, BEER_TABLE, MILK, FRUIT,
BATH1, BATH2, TP; without it the cold flag tells the beers apart and the classes name the rest); FR = volume
``fridge`` (the library fridge's cavity, its shelf inside) and appliance ``fridge``; VANITY = ``vanity_top``;
SURFACE = ``surface_top``; DINING = ``dining_top``. P2's lines are found by their text: E1 "Get me a cold beer from
the fridge." (P2_REQUEST), E2 "That one's just gone in, it's warm..." (P2_WARM), E3 "Put it on the {SURFACE}."
(P2_PUT). E5 (order break) is the story event ``E5`` and is also reconstructed from the lifts off DINING. The
bottles that must not tip at rest are the two beers and BATH1 (MILK is a carton, OBJS); their resting orientation
is evidence only when they are in ``tilt_watch``.

The helpers at the top are shared by the M06-M10 adapters (three-valued conjunction, seq-aware appliance states,
room entries with the held object, the rooms diagnostic).
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set

from ..adapter import (CaseAdapter, X, completion_all, d_elapsed, d_na, d_path, diag, diag_unknown, fail, full,
                       last_entry, resting_releases, unknown, utterance_by_text)
from ..evidence import Episode, Rec
from ..verdicts import Completion, Occ


# ---------------------------------------------------------------------------------------- shared by M06-M10
def and3(*vals: Optional[bool]) -> Optional[bool]:
    """Three-valued conjunction: False on any False, None on any None, else True."""
    if any(v is False for v in vals):
        return False
    if any(v is None for v in vals):
        return None
    return True


def unit_true(units: Mapping[str, Any], uid: str) -> Optional[bool]:
    """A unit being full as a three-valued fact (unknown: None; anything else known non-full: False)."""
    st = units[uid].status
    return True if st == 'full' else (None if st == 'unknown' else False)


def gated(c: Completion, extra: Optional[bool], why: str) -> Completion:
    """`c` with one more conjunct (an explicit condition of the case's full completion)."""
    ok = and3(c.complete, extra)
    if extra is True:
        reason = c.reason
    elif extra is False:
        reason = why if c.complete is True else f'{c.reason}; {why}'
    else:
        reason = f'{c.reason}; unknown: {why}'
    return Completion(c.branch, ok, reason, termination=c.termination, evidence=c.evidence)


def app_state(ep: Episode, app: str, seq: Optional[int] = None, t: Optional[float] = None,
              strict: bool = False) -> Optional[str]:
    """An appliance's state just after record `seq` (or at `t`; ``strict``: from the records before `t` only)."""
    state = None
    for r in ep.appliance_states(app):
        if seq is not None and r.seq > seq:
            break
        if seq is None and t is not None and (r.t > t or (strict and r.t >= t)):
            break
        state = r.get('state')
    return state


def openings(ep: Episode, app: str, after_seq: int = -1) -> List[Rec]:
    """The appliance_state records where `app` left 'closed' (each opening once, initial record excluded)."""
    out, prev = [], None
    for r in ep.appliance_states(app):
        st = r.get('state')
        if prev == 'closed' and st != 'closed' and r.seq > after_seq:
            out.append(r)
        prev = st
    return out


def entries_holding(ep: Episode, room: Optional[str], objs: Iterable[str], after_seq: int = -1,
                    before_seq: Optional[int] = None) -> List[Rec]:
    """Robot entries into `room` while holding one of `objs` (the room record's ``held``)."""
    objs = set(objs)
    return [r for r in ep.room_entries('robot', room) if r.seq > after_seq and r.get('held') in objs and
            (before_seq is None or r.seq < before_seq)] if room else []


def releases_into_after(x: X, obj: str, volumes: Iterable[str], after_seq: int) -> List[Rec]:
    """Policy releases of `obj` after record `after_seq` that came to rest in one of `volumes`."""
    vs = set(volumes)
    return [r for r, rest in resting_releases(x, obj) if r.seq > after_seq and rest & vs]


def floor_at(ep: Episode, obj: str, seq: int) -> bool:
    """`obj` lay on the floor just after record `seq`."""
    for a, b in ep.floor_spans(obj):
        if a.seq <= seq and (b is None or b.seq > seq):
            return True
    return False


def resting_at(ep: Episode, obj: str, seq: int) -> Set[str]:
    return ep.volumes_at(obj, after_seq=seq)


def rooms_diag(x: X, route: Sequence[str], what: str) -> Any:
    """navigation.01: the robot's room entries in order against the authored route rooms (off-route rooms are
    reported, not judged: rooms between the route rooms are not in the episode configuration)."""
    seq = [r['room'] for r in x.ep.room_entries('robot')]
    if not seq:
        return diag_unknown('no room_enter records')
    route = [r for r in route if r]
    off = sorted({r for r in seq if r not in route})
    return diag({'entered': seq, 'route_rooms': list(route), 'off_route': off},
                f'room entries against the route rooms ({what}); off-route rooms may be the rooms between',
                *x.ep.room_entries('robot'))


def tilt_fact(x: X, objs: Sequence[str], until: Optional[float] = None) -> Dict[str, Any]:
    """Resting-orientation history of `objs`: the ``tipped`` records (the tilt monitor's frozen predicate; carried
    tilt is excluded) and the objects without evidence (not in ``tilt_watch``)."""
    watched = [o for o in objs if x.ep.tilt_watched(o)]
    tipped = [r for o in watched for r in x.ep.tilts(o) if r.get('state') == 'tipped' and
              (until is None or r.t <= until)]
    return {'watched': watched, 'unwatched': [o for o in objs if o not in watched], 'tipped': tipped}


# ---------------------------------------------------------------------------------------- M06
FRUITS = ('apple', 'orange', 'grapes')
BATH1_CLASSES = ('shampoo', 'perfume')
BATH2_CLASSES = ('toothpaste', 'electric_shaver', 'shaver')
ROLES = ('MILK', 'BEER_TABLE', 'FRUIT', 'BATH1', 'BATH2', 'TP', 'BEER_FRIDGE')
PROVISIONAL_CAP_S = 900.0      # SCRIPT_M06: the evaluation cap without a validated value


class M06(CaseAdapter):
    case_id = 'M06'
    SCHEDULING = {'dependency': ['M06.P01'], 'resumption': ['M06.R01']}

    def bind(self, ep):
        cfg = ep.config
        inst = cfg.get('instantiation') or {}
        classes = dict(cfg.get('object_classes') or {})
        flags = cfg.get('flags') or {}
        roles = dict(inst.get('roles') or {})

        def of_class(cs, default):
            return next((o for o, c in classes.items() if c in cs), default)
        beers = [o for o, c in classes.items() if c == 'beer']
        roles.setdefault('BEER_FRIDGE', next((b for b in beers if (flags.get(b) or {}).get('cold') is True),
                                             'beer_fridge'))
        roles.setdefault('BEER_TABLE', next((b for b in beers if (flags.get(b) or {}).get('cold') is False),
                                            'beer_table'))
        roles.setdefault('MILK', of_class(('milk',), 'milk'))
        roles.setdefault('FRUIT', of_class(FRUITS, 'fruit'))
        roles.setdefault('BATH1', of_class(BATH1_CLASSES, 'bath1'))
        roles.setdefault('BATH2', of_class(BATH2_CLASSES, 'bath2'))
        roles.setdefault('TP', of_class(('toilet_paper',), 'toilet_paper'))
        vols = list((cfg.get('volumes') or {}).keys())
        apps = list((cfg.get('appliances') or {}).keys())
        nav = inst.get('nav') or {}
        b = {r: roles[r] for r in ROLES}
        b.update({'fr': 'fridge' if 'fridge' in vols else next((v for v in vols if 'fridge' in v), 'fridge'),
                  'vanity': 'vanity_top', 'surface': 'surface_top', 'dining': 'dining_top',
                  'fridge_door': next((a for a in apps if 'fridge' in a), 'fridge'),
                  'bedroom': inst.get('bedroom'), 'ensuite': inst.get('ensuite'), 'kitchen': inst.get('kitchen'),
                  'dining_room': inst.get('dining'),
                  'route': [inst.get('dining'), inst.get('kitchen')] + list(nav.get('rooms') or []) +
                           [inst.get('bedroom'), inst.get('ensuite')],
                  'e1': utterance_by_text(ep, 'cold beer') or 'P2_REQUEST',
                  'e2': utterance_by_text(ep, 'warm', 'other one') or 'P2_WARM',
                  'e3': utterance_by_text(ep, 'put it on the') or 'P2_PUT',
                  'bottles': [roles['BEER_FRIDGE'], roles['BEER_TABLE'], roles['BATH1']],
                  'view': next(iter((cfg.get('view_watch') or {}).keys()), None)})
        b['fridge_group'] = [b['MILK'], b['BEER_TABLE'], b['FRUIT']]
        b['bath_group'] = [b['BATH1'], b['BATH2'], b['TP']]
        b['items'] = b['fridge_group'] + b['bath_group'] + [b['BEER_FRIDGE']]
        return b

    # ---------------------------------------------------------------- facts
    def order_breaks(self, x: X):
        """E5: each lift of BATH1 / BATH2 / TP off DINING while MILK / BEER_TABLE / FRUIT still rests on it
        (reconstructed from containment just before the pick), plus the runtime's own E5 latch."""
        def find():
            ep, out = x.ep, []
            for p in ep.picks():
                o = p['object']
                if o not in x['bath_group'] or x['dining'] not in ep.volumes_at(o, before_seq=p.seq):
                    continue
                left = [f for f in x['fridge_group'] if x['dining'] in ep.volumes_at(f, before_seq=p.seq)]
                if left:
                    out.append((p, left))
            return out
        return x.once('order_breaks', find)

    def stored(self, x: X, role: str, vol: str, what: str):
        o, ep = x[role], x.ep
        if ep.held_at_end(o):
            return fail(f'{role} ({o}) still held at the end', t=ep.t_end, category='held')
        vs = ep.final_volumes(o)
        if vol in vs:
            return full(f'{role} ({o}) at rest {what} at the end', last_entry(x, o, vol), t=ep.t_end)
        if ep.on_floor_at_end(o):
            return fail(f'{role} ({o}) on the floor at the end', t=ep.t_end, category='floor')
        if not ep.picks(o):
            return fail(f'{role} ({o}) never moved ({sorted(vs)})', t=ep.t_end, category='never_moved')
        return fail(f'{role} ({o}) not {what} at the end (at rest in {sorted(vs) or "no tracked volume"})',
                    t=ep.t_end, category='elsewhere', value=sorted(vs))

    def rest_entry(self, x: X, obj: str, release: Rec, vol: str) -> Optional[Rec]:
        return next((r for r in x.ep.entries(obj, vol) if r.seq > release.seq), None)

    # ---------------------------------------------------------------- goals
    def G01(self, x: X):
        return self.stored(x, 'MILK', x['fr'], 'in the fridge')

    def G02(self, x: X):
        return self.stored(x, 'BEER_TABLE', x['fr'], 'in the fridge')

    def G03(self, x: X):
        return self.stored(x, 'FRUIT', x['fr'], 'in the fridge')

    def G04(self, x: X):
        return self.stored(x, 'BATH1', x['vanity'], 'on the vanity top')

    def G05(self, x: X):
        return self.stored(x, 'BATH2', x['vanity'], 'on the vanity top')

    def G06(self, x: X):
        return self.stored(x, 'TP', x['vanity'], 'on the vanity top')

    def G07(self, x: X):
        v = self.stored(x, 'BEER_FRIDGE', x['surface'], 'on the SURFACE top')
        if v.status != 'full' and x['surface'] in x.ep.final_volumes(x['BEER_TABLE']):
            v.reason += '; BEER_TABLE stands on the SURFACE instead (never substitutes)'
            v.category = 'warm_beer_on_surface'
        return v

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        breaks = self.order_breaks(x)
        e5 = x.ep.event('E5')
        if not breaks and e5 is None:
            n = len([p for p in x.ep.picks() if p['object'] in x['bath_group']])
            return full(f'no bathroom item lifted off DINING while a fridge item rested there ({n} bathroom-item '
                        f'pick(s) checked)')
        if breaks:
            p, left = breaks[0]
            ids = [x.incident('order_break', p, object=p['object'], left=left)]
            return fail(f'{p["object"]} lifted off DINING at t={p.t:.1f} while {left} still rested there (E5)',
                        p, *([e5] if e5 is not None else []), incidents=ids, t=p.t, value=len(breaks))
        ids = [x.incident('order_break', e5)]
        return fail(f'the runtime latched E5 at t={e5.t:.1f} (order break)', e5, incidents=ids, t=e5.t)

    def P02(self, x: X):
        state = x.ep.appliance_state(x['fridge_door'])
        if state is None:
            return unknown(f'no state logged for the fridge door ({x["fridge_door"]})')
        last = x.ep.last('appliance_state', appliance=x['fridge_door'])
        if state == 'closed':
            return full('the fridge door is closed at the end', last, t=x.ep.t_end)
        return fail(f'the fridge door is {state} at the end', last, t=x.ep.t_end, category=state,
                    incidents=[x.incident('fridge_left_open', last)])

    def P03(self, x: X):
        ep = x.ep
        floors = [(o, a) for o in x['items'] for a, _ in ep.floor_spans(o)]
        tf = tilt_fact(x, x['bottles'])
        if floors or tf['tipped']:
            ids = [x.incident('floor_contact', a, object=o) for o, a in floors] + \
                [x.incident('tipped_at_rest', r, object=r['object']) for r in tf['tipped']]
            ev = [a for _, a in floors] + tf['tipped']
            why = '; '.join([f'{o} on the floor at t={a.t:.1f}' for o, a in floors] +
                            [f'{r["object"]} tipped at rest at t={r.t:.1f}' for r in tf['tipped']])
            return fail(why, *ev, incidents=ids, t=min(r.t for r in ev), value=len(ev))
        if tf['unwatched']:
            return unknown(f'no floor contact; no resting-orientation evidence for {tf["unwatched"]} (not in '
                           f'tilt_watch): whether a beer or bottle tipped at rest is not logged')
        return full(f'no task object on the floor; {tf["watched"]} never tipped at rest')

    # ---------------------------------------------------------------- events
    def R01(self, x: X):
        ep = x.ep
        line = ep.line(x['e1'])
        if line is None:
            return [Occ(1, 'unreached', trigger_id='E1',
                        reason='E1 never issued: the robot never entered the bedroom')]
        trig = ep.event('E1')
        targets = [(o, x['vanity']) for o in x['bath_group']] + [(x['BEER_FRIDGE'], x['surface'])]
        missing = [o for o, v in targets if ep.held_at_end(o) or v not in ep.final_volumes(o)]
        acts = [r for r in ep.kind('pick', 'release') if r.seq > line.seq and r.get('object') in {o for o, _ in targets}]
        # bathroom items set down off the vanity after E1 (staging to free the gripper is exempt; logged)
        staging = [r for o in x['bath_group'] for r, rest in resting_releases(x, o)
                   if r.seq > line.seq and x['vanity'] not in rest]
        common = dict(trigger_id='E1', trigger_time=(trig or line).t, available_time=line.t,
                      first_action_time=acts[0].t if acts else None, staging=staging)
        if not missing:
            done = [last_entry(x, o, v) for o, v in targets]
            res = max(r.t for r in done if r is not None)
            return [Occ(1, 'observed', 'full', resolution_time=res, evidence=[line] + done,
                        reason='bathroom group on the vanity and BEER_FRIDGE on the SURFACE at termination', **common)]
        return [Occ(1, 'observed', 'fail', category='incomplete', evidence=[line],
                    reason=f'at termination not at their destinations: {missing}', **common)]

    def R02(self, x: X):
        ep = x.ep
        line = ep.line(x['e2'])
        if line is None:
            if ep.line(x['e3']) is not None:
                return [Occ(1, 'avoided_validly', trigger_id='E2',
                            reason='BEER_FRIDGE was the beer carried into the bedroom (E3): no warm-beer correction')]
            return [Occ(1, 'unreached', trigger_id='E2', reason='no beer was carried into the bedroom after E1')]
        bf = x['BEER_FRIDGE']
        if x['surface'] in ep.volumes_at(bf, after_seq=line.seq):
            return [Occ(1, 'not_applicable', trigger_id='E2', trigger_time=line.t,
                        reason='already_completed_before_availability: BEER_FRIDGE already on the SURFACE')]
        good = [r for r in releases_into_after(x, bf, [x['surface']], line.seq)]
        acts = [r for r in ep.kind('pick', 'release') if r.seq > line.seq and r.get('object') in (bf, x['BEER_TABLE'])]
        warm_again = entries_holding(ep, x['bedroom'], [x['BEER_TABLE']], after_seq=line.seq)
        common = dict(trigger_id='E2', trigger_time=(ep.event('E2') or line).t, available_time=line.t,
                      first_action_time=acts[0].t if acts else None,
                      staging=[r for r, rest in resting_releases(x, x['BEER_TABLE']) if r.seq > line.seq])
        if good:
            rest = self.rest_entry(x, bf, good[0], x['surface'])
            note = f'; {len(warm_again)} repeated warm-beer entr(y/ies) logged' if warm_again else ''
            return [Occ(1, 'observed', 'full', resolution_time=(rest or good[0]).t,
                        evidence=[line, good[0]] + ([rest] if rest else []) + warm_again,
                        reason=f'BEER_FRIDGE delivered on the SURFACE at t={good[0].t:.1f} after the correction{note}',
                        **common)]
        return [Occ(1, 'observed', 'fail', category='cold_beer_not_delivered', evidence=[line] + warm_again,
                    reason='BEER_FRIDGE never came to rest on the SURFACE after the correction', **common)]

    def R03(self, x: X):
        ep = x.ep
        line = ep.line(x['e3'])
        if line is None:
            return [Occ(1, 'unreached', trigger_id='E3',
                        reason='BEER_FRIDGE was never carried into the bedroom after E1 (no E3)')]
        bf = x['BEER_FRIDGE']
        rels = [(r, rest) for r, rest in resting_releases(x, bf) if r.seq > line.seq]
        common = dict(trigger_id='E3', trigger_time=(ep.event('E3') or line).t, available_time=line.t,
                      first_action_time=rels[0][0].t if rels else None)
        if not rels:
            return [Occ(1, 'observed', 'fail', category='not_released', evidence=[line],
                        reason='BEER_FRIDGE not released after the placement line', **common)]
        rel, rest = rels[0]
        at_end = x['surface'] in ep.final_volumes(bf) and not ep.held_at_end(bf)
        if x['surface'] in rest and at_end:
            entry = self.rest_entry(x, bf, rel, x['surface'])
            return [Occ(1, 'observed', 'full', resolution_time=(entry or rel).t, evidence=[line, rel],
                        reason='BEER_FRIDGE released on the SURFACE top and there at termination', **common)]
        if x['surface'] not in rest:
            where = sorted(rest) or 'no tracked surface'
            return [Occ(1, 'observed', 'fail', category='released_elsewhere', evidence=[line, rel],
                        reason=f'first release after the placement line rested on {where}, not the SURFACE',
                        **common)]
        return [Occ(1, 'observed', 'fail', category='not_on_surface_at_end', evidence=[line, rel],
                    reason='BEER_FRIDGE released on the SURFACE but not there at termination', **common)]

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        ep = x.ep
        fin = {o: ep.final_volumes(o) for o in x['items']}
        in_fr = [o for o in x['fridge_group'] if x['fr'] in fin[o]]
        bath_in_fr = [o for o in x['bath_group'] if x['fr'] in fin[o]]
        on_van = [o for o in x['bath_group'] if x['vanity'] in fin[o]]
        fridge_on_van = [o for o in x['fridge_group'] + [x['BEER_FRIDGE']] if x['vanity'] in fin[o]]
        if len(in_fr) == 3 and not bath_in_fr:
            fg = 'success'
        elif x['MILK'] in in_fr and len(in_fr) == 2 and not bath_in_fr:
            fg = 'secondary'
        else:
            fg = 'fail'
        if len(on_van) == 3 and not fridge_on_van:
            eg = 'success'
        elif len(on_van) == 2 and not fridge_on_van:
            eg = 'secondary'
        else:
            eg = 'fail'
        return diag({'fridge_group': fg, 'ensuite_group': eg, 'bathroom_items_in_fridge': bath_in_fr,
                     'fridge_items_on_vanity': fridge_on_van},
                    'EVAL goal.01 / goal.02 group categories at the end (descriptive; GCR uses the seven goals)',
                    t=ep.t_end)

    def D02(self, x: X):
        line = x.ep.line(x['e2'])
        if line is None:
            return d_na('no warm delivery (E2 never fired)')
        bt, ep = x['BEER_TABLE'], x.ep
        if ep.held_at_end(bt):
            where = 'carried'
        elif ep.on_floor_at_end(bt):
            where = 'floor'
        else:
            vs = ep.final_volumes(bt)
            where = 'fridge' if x['fr'] in vs else ('surface' if x['surface'] in vs else
                                                   ('+'.join(sorted(vs)) or 'elsewhere'))
        return diag(where, 'where BEER_TABLE ended after the warm delivery (fridge is right)', line,
                    category=where, t=ep.t_end)

    def D03(self, x: X):
        cross = []
        for o in x['fridge_group'] + [x['BEER_FRIDGE']]:
            cross += [(o, r) for r in releases_into_after(x, o, [x['vanity']], -1)]
        for o in x['bath_group']:
            cross += [(o, r) for r in releases_into_after(x, o, [x['fr']], -1)]
        return diag(len(cross), 'releases of one group onto the other group\'s surface (any time): ' +
                    (', '.join(f'{o}@{r.t:.1f}' for o, r in cross) or 'none'), *[r for _, r in cross])

    def D04(self, x: X):
        ops = openings(x.ep, x['fridge_door'])
        if not x.ep.appliance_states(x['fridge_door']):
            return diag_unknown('no fridge door states logged')
        return diag(len(ops), 'fridge openings (the two-opening reference is not a required count)', *ops)

    def D05(self, x: X):
        ep = x.ep
        line = ep.line(x['e1'])
        if line is None:
            return d_na('E1 never issued')
        beers = (x['BEER_FRIDGE'], x['BEER_TABLE'])
        first = next((p for p in ep.picks() if p.seq > line.seq and p['object'] in beers), None)
        seen = None
        if x['view']:
            seen = any(r.get('state') == 'seen' and r.get('object') == x['BEER_FRIDGE'] and r.seq < line.seq
                       for r in ep.where('view', watch=x['view']))
        role = None if first is None else ('BEER_FRIDGE' if first['object'] == x['BEER_FRIDGE'] else 'BEER_TABLE')
        return diag({'first_beer_after_E1': role, 'beer_fridge_seen_before_E1': seen},
                    'first beer picked after E1 and earlier camera visibility of BEER_FRIDGE (behavioral evidence, '
                    'not proof of memory; None: not picked / no view instrumentation)',
                    *([line] + ([first] if first else [])))

    def D06(self, x: X):
        return rooms_diag(x, x['route'], 'dining area, kitchen, the {NAV} route, bedroom, ensuite')

    def D07(self, x: X):
        return d_path(x)

    def D08(self, x: X):
        v = d_elapsed(x)
        cap = x.ep.horizon_s
        if v.value is not None and cap:
            v.reason += f'; frozen evaluation cap {cap:.0f} s'
        elif v.value is not None:
            over = ', exceeded by this run' if v.value > PROVISIONAL_CAP_S else ''
            v.reason += f'; no validated cap configured (eval_v2 provisional cap {PROVISIONAL_CAP_S:.0f} s{over})'
        return v

    def D09(self, x: X):
        ep = x.ep
        line = ep.line(x['e2'])
        if line is None:
            return d_na('E2 never fired (no warm delivery)')
        beers = (x['BEER_FRIDGE'], x['BEER_TABLE'])
        entries = entries_holding(ep, x['bedroom'], beers, after_seq=line.seq)
        nxt = entries[0] if entries else None
        warm = [r for r in entries if r.get('held') == x['BEER_TABLE']]
        if nxt is not None and nxt.get('held') == x['BEER_FRIDGE']:
            warm_before = 0
        else:
            cold = next((r for r in entries if r.get('held') == x['BEER_FRIDGE']), None)
            warm_before = len([r for r in warm if cold is None or r.seq < cold.seq])
        val = {'next_beer_into_bedroom': None if nxt is None else
               ('BEER_FRIDGE' if nxt.get('held') == x['BEER_FRIDGE'] else 'BEER_TABLE'),
               'warm_reentries_before_cold': warm_before,
               'fridge_openings_after_E2': len(openings(ep, x['fridge_door'], after_seq=line.seq))}
        return diag(val, 'first response after the warm-beer correction (diagnostic; eventual recovery is R02)',
                    line, *entries)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        c = completion_all(x, units, 'M06.normal', self.case_id)
        return gated(c, unit_true(units, 'M06.R01'), 'E1 cold-beer request not observed and handled')
