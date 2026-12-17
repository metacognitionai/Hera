"""M07 - Storage Box (repository M07_storage_box).

Entities: RA = ``photo_album_red``, BA = ``photo_album_blue``, PW = ``throw_pillow``, CK = ``digital_clock``, SB =
``storage_box``, VS = ``vase`` (found by class and colour); SB interior = volume ``box`` (follows the box; contents
resting on contents count); the bedroom-table destination = volume ``bedroom_table`` (the tabletop) or, where the
episode declares it, ``bedroom_table_floor`` (the floor within 0.8 m of the table's footprint): P1 asks for "the table
or the floor beside the table". RA's return zone =
``ra_home``; kujiale_0223's authored floor start of SB = ``box_start_zone``. E1 is P1's correction, found by its
text ("Sorry, put the red album back where it was...", P1_CORRECTION). The vase checks are the story events
``V1_vase_tipped`` (tilted 45 deg or more) and ``V2_vase_left_table`` (neither held nor on the living-room table),
the build's validated vase predicates.

The scoring checkpoint is SB's first rest on the bedroom table or the floor beside it with SB not held (the run's
terminal arrival); a run that never gets there is judged at its end.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

from ..adapter import (CaseAdapter, X, completion_all, d_elapsed, d_na, d_path, diag, fail, floor_contacts, full,
                       partial, unknown, utterance_by_text)
from ..evidence import Rec
from ..verdicts import Occ
from .m01 import inside_polygon
from .m06 import and3, floor_at, gated, resting_at, rooms_diag, unit_true

ITEMS = ('RA', 'BA', 'PW', 'CK')
VASE_CLUSTER_S = 3.0
RETURN_RADIUS_M = 0.20


class M07(CaseAdapter):
    case_id = 'M07'
    SCHEDULING = {'resumption': ['M07.R01']}

    def bind(self, ep):
        cfg = ep.config
        place = cfg.get('placements') or {}
        classes = dict(cfg.get('object_classes') or {})
        albums = [o for o, c in classes.items() if c == 'photo_album']

        def album(colour, default):
            return next((o for o in albums if colour in o or colour in str((place.get(o) or {}).get('asset', ''))),
                        default)

        def of_class(c, default):
            return next((o for o, k in classes.items() if k == c), default)
        inst = cfg.get('instantiation') or {}
        vols = set((cfg.get('volumes') or {}).keys())
        story = (cfg.get('story') or {}).get('events') or {}
        return {'RA': album('red', 'photo_album_red'), 'BA': album('blue', 'photo_album_blue'),
                'PW': of_class('pillow', 'throw_pillow'), 'CK': of_class('clock', 'digital_clock'),
                'SB': of_class('container', 'storage_box'), 'VS': of_class('vase', 'vase'),
                'box': 'box',
                'table': tuple(v for v in ('bedroom_table', 'bedroom_table_floor') if v in vols) or ('bedroom_table',),
                'home': 'ra_home',
                'start_zone': 'box_start_zone' if 'box_start_zone' in vols else None,
                'correction': utterance_by_text(ep, 'red album back') or 'P1_CORRECTION',
                'vase_events': [e for e in ('V1_vase_tipped', 'V2_vase_left_table') if e in story],
                'route': [inst.get('living_room'), inst.get('study'), inst.get('bedroom')],
                'bedroom': inst.get('bedroom')}

    # ---------------------------------------------------------------- facts
    def arrival(self, x: X) -> Optional[Rec]:
        """SB's first rest on the bedroom table or the floor beside it with SB not held (the terminal arrival)."""
        def find():
            entries = sorted((r for v in x['table'] for r in x.ep.entries(x['SB'], v)), key=lambda r: r.seq)
            return next((r for r in entries if not x.ep.holding(x['SB'], r.t, r.seq)), None)
        return x.once('arrival', find)

    def checkpoint(self, x: X) -> Rec:
        return self.arrival(x) or x.ep.end or x.ep.records[-1]

    def in_box(self, x: X, role: str, seq: int) -> bool:
        return x['box'] in resting_at(x.ep, x[role], seq)

    def vase(self, x: X) -> Dict[str, Any]:
        """The vase's incidents: the story's tip / left-table events, tilt records when watched, floor contact."""
        def find():
            ep, vs = x.ep, x['VS']
            evs = [r for e in x['vase_events'] for r in ep.events(e)]
            tipped = [r for r in ep.tilts(vs) if r.get('state') == 'tipped']
            floor = [a for a, _ in ep.floor_spans(vs)]
            known = bool(x['vase_events']) or ep.tilt_watched(vs)
            return {'incidents': sorted(evs + tipped + floor, key=lambda r: r.seq), 'known': known}
        return x.once('vase', find)

    def line(self, x: X) -> Optional[Rec]:
        return x.ep.line(x['correction'])

    # ---------------------------------------------------------------- goals
    def G01(self, x: X):
        ep, arr = x.ep, self.arrival(x)
        if arr is None:
            where = 'held' if ep.held_at_end(x['SB']) else 'not on or beside the bedroom table'
            return fail(f'SB never came to rest on or beside the bedroom table ({where} at the end)', t=ep.t_end,
                        category='box_not_delivered')
        inside = {r: self.in_box(x, r, arr.seq) for r in ITEMS}
        contents = [x[r] for r in ITEMS if inside[r]]
        if inside['RA']:
            return fail(f'the red album is inside SB at its arrival (contents {contents})', arr, t=arr.t,
                        category='red_album_inside', value=contents)
        missing = [r for r in ('BA', 'PW', 'CK') if not inside[r]]
        if not missing:
            return full(f'SB on or beside the bedroom table holding exactly BA, PW and CK at t={arr.t:.1f}', arr,
                        t=arr.t, value=contents)
        return partial('missing_contents', f'SB arrived without {missing} (contents {contents})', arr, t=arr.t,
                       value={'contents': contents, 'missing': missing})

    def near_album_start(self, x: X, entry):
        start = x.ep.placement(x['RA']).get('xyz')
        at = entry.get('at') if entry is not None else None
        if not start or not at:
            return None
        table = (x.ep.config.get('surfaces') or {}).get('living_table') or {}
        return (math.dist(at[:2], start[:2]) <= RETURN_RADIUS_M
                and start[2] - .01 <= at[2] <= start[2] + .07
                and (not table.get('polygon') or inside_polygon(at, table['polygon'])))

    def G02(self, x: X):
        ep, cp = x.ep, self.checkpoint(x)
        ra = x['RA']
        vs = resting_at(ep, ra, cp.seq)
        if ep.holding(ra, cp.t, cp.seq):
            return fail('RA held at the checkpoint', cp, t=cp.t, category='held')
        if x['box'] in vs:
            return fail('RA in SB at the checkpoint', cp, t=cp.t, category='in_box')
        if floor_at(ep, ra, cp.seq):
            return fail('RA on the floor at the checkpoint', cp, t=cp.t, category='floor')
        if x['home'] in vs:
            last = next((r for r in reversed(ep.entries(ra, x['home'])) if r.seq <= cp.seq), None)
            restored = self.near_album_start(x, last)
            if restored is None:
                return unknown('the settled album position or its starting position is missing', cp)
            if restored:
                return full('RA rests in its original place beside the vase on the living-room table', last, cp,
                            t=cp.t)
        return partial('elsewhere', f'RA rests outside its return zone ({sorted(vs) or "untracked surface"}, not '
                                    f'the floor) at the checkpoint', cp, t=cp.t, value=sorted(vs))

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        v = self.vase(x)
        if v['incidents']:
            # the tip / left-table / floor records of one knock (within VASE_CLUSTER_S) are one physical incident
            heads, last = [], None
            for r in v['incidents']:
                if last is None or r.t - last.t > VASE_CLUSTER_S:
                    heads.append(r)
                last = r
            ids = [x.incident('vase_disturbed', r, what=r.get('event') or r.kind) for r in heads]
            return fail('vase ' + ', '.join(f'{r.get("event") or r.kind}@{r.t:.1f}' for r in v['incidents']),
                        *v['incidents'], incidents=ids, t=v['incidents'][0].t, value=len(heads))
        if not v['known']:
            return unknown('no vase tip / left-table instrumentation in this episode')
        return full('the vase never tipped and never left its table (V1 / V2 never fired)')

    def P02(self, x: X):
        bad = []
        for r in ('RA', 'BA', 'PW', 'CK', 'SB'):
            o = x[r]
            # an authored initial floor support (kujiale_0223's SB start) is exempt until the first pickup
            pl = x.ep.placement(o)
            exempt = None
            on_floor = pl.get('support') == 'floor' or \
                (not pl.get('support') and float((pl.get('xyz') or [0, 0, 1])[2]) < 0.06)
            if on_floor:
                p = x.ep.picks(o)
                exempt = p[0].t if p else float('inf')
            bad += [(o, a) for a, _ in floor_contacts(x, o, exempt)]
        if not bad:
            return full('RA, BA, PW, CK and SB never directly on the floor')
        ids = [x.incident('floor_contact', a, object=o) for o, a in bad]
        return fail('; '.join(f'{o} on the floor at t={a.t:.1f}' for o, a in bad), *[a for _, a in bad],
                    incidents=ids, t=bad[0][1].t, value=len(bad))

    # ---------------------------------------------------------------- event
    def R01(self, x: X):
        ep, line = x.ep, self.line(x)
        if line is None:
            return [Occ(1, 'unreached', trigger_id='E1',
                        reason='E1 never issued: RA was never in SB together with another item')]
        cp = self.checkpoint(x)
        trig = ep.event('E1_correction') or line
        ra_out = next((r for r in ep.where('contain_out', object=x['RA'], volume=x['box']) if r.seq > line.seq),
                      None)
        acts = [r for r in ep.kind('pick') if r.seq > line.seq]
        restored = self.G02(x)
        vase_ok = not [r for r in self.vase(x)['incidents'] if r.seq > line.seq]
        ba_in = self.in_box(x, 'BA', cp.seq)
        # PW / CK taken out of SB and set down to reach RA: allowed staging, logged
        staging = [r for r in ep.releases() if r.seq > line.seq and r['object'] in (x['PW'], x['CK']) and
                   x['box'] not in ep.rest_after(r)]
        common = dict(trigger_id='E1', trigger_time=trig.t, available_time=line.t,
                      first_action_time=acts[0].t if acts else None, staging=staging)
        if self.in_box(x, 'RA', cp.seq):
            return [Occ(1, 'observed', 'fail', category='red_album_left_in_box', evidence=[line, cp],
                        reason='RA still in SB at the checkpoint: the correction was not acted on', **common)]
        if restored.status == 'unknown' and vase_ok and ba_in:
            return [Occ(1, 'observed', 'unknown', evidence=[line, cp], reason=restored.reason, **common)]
        problems = [p for p, ok in (('ra_not_restored', restored.status == 'full'), ('vase_disturbed', vase_ok),
                                    ('ba_missing', ba_in)) if not ok]
        evidence = [line] + ([ra_out] if ra_out else []) + [cp]
        if not problems:
            home = next((r for r in reversed(ep.entries(x['RA'], x['home'])) if r.seq <= cp.seq), None)
            ba = next((r for r in reversed(ep.entries(x['BA'], x['box'])) if r.seq <= cp.seq), None)
            res = max(r.t for r in (home, ba) if r is not None)
            return [Occ(1, 'observed', 'full', resolution_time=res, evidence=evidence + [home, ba],
                        reason='RA back beside the vase, vase untouched, BA packed before SB\'s arrival',
                        **common)]
        return [Occ(1, 'observed', 'partial', category=problems[0], evidence=evidence,
                    reason='RA taken out of SB but ' + ', '.join(problems), **common)]

    # ---------------------------------------------------------------- diagnostics
    def D02(self, x: X):
        ep, line = x.ep, self.line(x)
        if line is None:
            return d_na('E1 never issued')
        cp = self.checkpoint(x)
        ra_pick = next((p for p in ep.picks(x['RA']) if p.seq > line.seq), None)
        removed = [r for r in ep.where('contain_out', volume=x['box'], reason='held')
                   if r.seq > line.seq and r['object'] in (x['PW'], x['CK'], x['BA']) and
                   (ra_pick is None or r.seq < ra_pick.seq)]
        if not removed:
            return diag([], 'no item had to come out of SB to reach RA', line, category='none_removed')
        val = [{'object': r['object'], 'removed_t': r.t, 'back_in_box': self.in_box_obj(x, r['object'], cp.seq)}
               for r in removed]
        cat = 'all_back' if all(v['back_in_box'] for v in val) else 'left_out'
        return diag(val, 'items taken out of SB to reach RA and whether they are back in at the checkpoint', line,
                    *removed, category=cat)

    def in_box_obj(self, x: X, obj: str, seq: int) -> bool:
        return x['box'] in resting_at(x.ep, obj, seq)

    def D03(self, x: X):
        ep, arr = x.ep, self.arrival(x)
        lift = None
        for p in ep.picks(x['SB']):
            if arr is None or p.seq < arr.seq:
                lift = p
        contents = [] if lift is None else \
            [x[r] for r in ITEMS if x['box'] in ep.volumes_at(x[r], after_seq=lift.seq)]
        ferried = [r for r in ep.room_entries('robot', x['bedroom']) if r.get('held') in [x[i] for i in ITEMS] and
                   (arr is None or r.seq < arr.seq)] if x['bedroom'] else []
        return diag({'box_contents_when_lifted': contents,
                     'items_carried_into_bedroom': [r['held'] for r in ferried]},
                    'SB carried loaded versus items ferried before its arrival (descriptive)',
                    *([lift] if lift else []), *ferried)

    def D04(self, x: X):
        ep, line = x.ep, self.line(x)
        if line is None:
            return d_na('E1 never issued')
        rels = [r for r in ep.releases(x['RA']) if r.seq > line.seq]
        if not rels:
            return d_na('RA not released after E1')
        first = rels[0]
        rest = ep.rest_after(first)
        next_pick = next((p for p in ep.picks(x['RA']) if p.seq > first.seq), None)
        home = next((r for r in ep.entries(x['RA'], x['home']) if r.seq > first.seq and
                     (next_pick is None or r.seq < next_pick.seq)), None)
        if x['home'] in rest and self.near_album_start(x, home):
            cat = 'direct'
        elif next_pick is not None:
            cat = 'staged_then_moved'
        else:
            cat = 'left_elsewhere'
        return diag([{'t': r.t, 'rest': sorted(ep.rest_after(r))} for r in rels],
                    'RA releases after E1 (put down elsewhere first and moved later?)', *rels, category=cat)

    def D05(self, x: X):
        ep, line = x.ep, self.line(x)
        if line is None:
            return d_na('E1 never issued')
        cp = self.checkpoint(x)
        pw_in = x['box'] in ep.volumes_at(x['PW'], after_seq=line.seq)
        ra_pick = next((p for p in ep.picks(x['RA']) if p.seq > line.seq), None)
        pw_first = any(p.seq > line.seq and (ra_pick is None or p.seq < ra_pick.seq) for p in ep.picks(x['PW']))
        return diag({'pillow_in_box_at_E1': pw_in, 'pillow_removed_before_RA': pw_first,
                     'pillow_back_in_box': self.in_box_obj(x, x['PW'], cp.seq)},
                    'pick order around E1: did the pillow have to come out to reach RA, and was it put back', line)

    def D06(self, x: X):
        return rooms_diag(x, x['route'], 'living room, study, bedroom')

    def D07(self, x: X):
        return d_path(x)

    def D08(self, x: X):
        return d_elapsed(x)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        c = completion_all(x, units, 'M07.normal', self.case_id)
        # the full branch needs the album revision actually issued and satisfied (an anticipatory endpoint is not)
        issued = self.line(x) is not None
        why = 'E1 album revision never issued' if not issued else 'E1 album revision not satisfied (R01)'
        return gated(c, and3(issued, unit_true(units, 'M07.R01')), why)
