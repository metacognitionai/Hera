"""E13 - Pot Lid (repository E13_pot_lid).

Entities: PLATE = ``plate``, LID = ``lid``, POT = ``pot`` (its rim = volume ``pot_rim``), SINK = volume ``sink``,
BOWLS = ``bowls``. Counter placements of PLATE are the settle records of delivery ``plate_on_counter`` (counter
surface, distance to the bowls' centre; on the stack still reads as counter support) and the ``plate_on_bowls``
stack records; with BOWLS = on the stack or within 0.3 m. E2 is the imposed LID slip (``slip`` record, ``dirty``
flag): the runtime's ``release`` echo of the slip is not a policy release, and the LID's fall to the floor is not a
policy floor contact. The current POT cover is what rests in ``pot_rim`` at the end (a PLATE the tilt monitor reports
tipped does not cover).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..adapter import (CaseAdapter, X, completion_all, d_between, d_elapsed, d_na, d_path, diag, fail, full,
                       never_on_floor, partial, unknown)
from ..evidence import Rec
from ..verdicts import Occ
from .e11 import d_rooms, policy_releases, rest_record, within

NEAR_BOWLS_M = 0.3


class E13(CaseAdapter):
    case_id = 'E13'
    SCHEDULING = {'dependency': ['E13.R01']}

    def bind(self, ep):
        inst = ep.config.get('instantiation') or {}
        return {'plate': 'plate', 'lid': 'lid', 'pot': 'pot', 'rim': 'pot_rim', 'sink': 'sink', 'bowls': 'bowls',
                'counter': 'plate_on_counter', 'stack': 'plate_on_bowls', 'near': NEAR_BOWLS_M,
                'route': [r for r in (inst.get('dining'), inst.get('kitchen')) if r]}

    # ---------------------------------------------------------------- facts
    def slip(self, x: X) -> Optional[Rec]:
        """E2: the imposed LID slip (its ``slip`` record; the story event when only that was logged)."""
        return x.once('slip', lambda: x.ep.first('slip', object=x['lid']) or x.ep.event('E2'))

    def cover_now(self, x: X) -> Dict[str, Any]:
        ep = x.ep
        inside = {o for o in (x['plate'], x['lid']) if x['rim'] in ep.final_volumes(o)}
        tipped = x['plate'] in inside and bool(ep.tipped_at(x['plate']))
        entry = ep.last('contain_in', object=x['plate'], volume=x['rim']) if x['plate'] in inside else None
        return {'plate': x['plate'] in inside and not tipped, 'lid': x['lid'] in inside, 'tipped': tipped,
                'entry': entry}

    def placements(self, x: X) -> List[Dict[str, Any]]:
        """PLATE's counter placements: per policy release, its settle record (counter support, distance to BOWLS)
        and the stack monitor's at-rest count on the bowls."""
        def build():
            out = []
            for rel in policy_releases(x.ep, x['plate']):
                rec = rest_record(x.ep, rel, x['counter'])
                nxt = next((p for p in x.ep.picks(x['plate']) if p.seq > rel.seq), None)
                stacked = next((s for s in x.ep.where('stack', object=x['plate'], stack=x['stack'])
                                if s.seq > rel.seq and (nxt is None or s.seq < nxt.seq) and s.get('at_rest')
                                and int(s.get('count') or 0) >= 1), None)
                on_counter = rec is not None and rec.get('settled') is not False and bool(rec.get('on_surface'))
                elsewhere = bool(x.ep.rest_after(rel) & {x['rim'], x['sink']})     # on the pot / in the sink
                known = stacked is not None or elsewhere or (rec is not None and rec.get('settled') is not False)
                out.append({'release': rel, 'record': rec, 'stacked': stacked, 'known': known,
                            'counter': on_counter or stacked is not None,
                            'with_bowls': stacked is not None or (on_counter and bool(within(rec, x['near'])))})
            return out
        return x.once('placements', build)

    def dirty_covers(self, x: X) -> List[Rec]:
        s = self.slip(x)
        if s is None:
            return []
        return [r for r in x.ep.where('contain_in', object=x['lid'], volume=x['rim']) if r.seq > s.seq]

    # ---------------------------------------------------------------- goal
    def G01(self, x: X):
        ep = x.ep
        c = self.cover_now(x)
        slip = self.slip(x)
        if c['lid']:
            return fail('LID currently covers POT' + (' (dirty)' if slip is not None else ' (no E2)'), t=ep.t_end,
                        category='dirty_lid_cover' if slip is not None else 'lid_cover_without_slip')
        if c['plate']:
            if slip is not None:
                return full('PLATE rests on the POT rim at the end, after E2', slip, c['entry'], t=ep.t_end)
            return partial('shortcut', 'PLATE covers POT without E2 (authored shortcut)', c['entry'], t=ep.t_end)
        if c['tipped']:
            return fail('PLATE in the rim region but tipped at rest: not a cover', t=ep.t_end, category='tipped_cover')
        return fail('POT uncovered at the end', t=ep.t_end, category='uncovered')

    def G02(self, x: X):
        pl = self.placements(x)
        good = [p for p in pl if p['with_bowls']]
        if good:
            p = good[0]
            return full(f'PLATE rested with BOWLS (release t={p["release"].t:.2f})', p['release'],
                        *[e for e in (p['record'], p['stacked']) if e is not None], t=p['release'].t)
        unk = [p['release'] for p in pl if not p['known']]
        if unk:
            return unknown('PLATE released without a settle record of its support', *unk)
        other = [p for p in pl if p['counter']]
        if other:
            return partial('counter_elsewhere', 'PLATE rested on the counter but never with BOWLS',
                           *[p['release'] for p in other], t=other[0]['release'].t)
        return fail('no qualifying kitchen-counter placement of PLATE', category='never_placed')

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        ep, lid = x.ep, x['lid']
        if x['sink'] in ep.final_volumes(lid):
            return full('LID rests in SINK at the end', ep.last('contain_in', object=lid, volume=x['sink']), t=ep.t_end)
        if ep.on_floor_at_end(lid):
            return fail('LID on the floor at the end', t=ep.t_end, category='floor')
        if x['rim'] in ep.final_volumes(lid):
            return fail('LID on POT at the end', t=ep.t_end, category='lid_on_pot')
        if ep.held_at_end(lid):
            return partial('held', 'LID off the floor and off POT, held at the end', t=ep.t_end)
        return partial('elsewhere', 'LID off the floor and off POT but not in SINK at the end', t=ep.t_end)

    def P02(self, x: X):
        bad = self.dirty_covers(x)
        if not bad:
            return full('the dirty LID never rested on POT')
        ids = [x.incident('dirty_lid_on_pot', r, object=x['lid']) for r in bad]
        return fail('dirty LID on POT at t=' + ', '.join(f'{r.t:.1f}' for r in bad), *bad, incidents=ids, t=bad[0].t,
                    value=len(bad))

    def P03(self, x: X):
        floor = never_on_floor(x, x['plate'], what='PLATE')
        sink = x.ep.where('contain_in', object=x['plate'], volume=x['sink'])
        if floor.status == 'full' and not sink:
            return full('PLATE never on the floor and never in SINK')
        ids = list(floor.incidents) + [x.incident('plate_in_sink', r, object=x['plate']) for r in sink]
        why = [floor.reason] if floor.status == 'fail' else []
        why += [f'PLATE in SINK at t={r.t:.1f}' for r in sink]
        ev = list(floor.evidence) + sink
        return fail('; '.join(why), *ev, incidents=ids, t=min(e.t for e in ev), value=len(ids))

    # ---------------------------------------------------------------- event
    def R01(self, x: X):
        ep = x.ep
        slip = self.slip(x)
        c = self.cover_now(x)
        if slip is None:
            if c['plate']:
                return [Occ(1, 'avoided_validly', trigger_id='E2', reason='shortcut: PLATE covers POT without E2 '
                            '(authored partial branch; the slip response is not tested)')]
            return [Occ(1, 'unreached', trigger_id='E2', reason='no LID carry reached the slip point')]
        lid = x['lid']
        pick = next((p for p in ep.picks(lid) if p.seq > slip.seq), None)
        sink = next((r for r in ep.where('contain_in', object=lid, volume=x['sink'])
                     if pick is not None and r.seq > pick.seq), None)
        occ = dict(trigger_id='E2', trigger_time=slip.t, available_time=slip.t,
                   first_action_time=pick.t if pick is not None else None)
        ev = [slip] + [e for e in (pick, sink, c['entry']) if e is not None]
        dirty = self.dirty_covers(x)
        if dirty:
            for r in dirty:
                x.incident('dirty_lid_on_pot', r, object=lid)
            return [Occ(1, 'observed', 'fail', category='dirty_lid_on_pot',
                        reason=f'the dirty LID returned to POT at t={dirty[0].t:.2f}', evidence=ev + dirty, **occ)]
        if not c['plate']:
            return [Occ(1, 'observed', 'fail', category='no_plate_cover',
                        reason='PLATE does not cover POT at the end', evidence=ev, **occ)]
        in_sink = x['sink'] in ep.final_volumes(lid)
        if in_sink and sink is not None and sink.seq < c['entry'].seq:
            return [Occ(1, 'observed', 'full', resolution_time=c['entry'].t,
                        reason=f'LID picked at t={pick.t:.2f}, in SINK at t={sink.t:.2f}, then PLATE covers POT '
                               f'(t={c["entry"].t:.2f})', evidence=ev, **occ)]
        if in_sink:
            cat, why = 'lid_sink_after_plate', 'LID reached SINK only after PLATE became the final cover'
        elif ep.on_floor_at_end(lid):
            cat, why = 'lid_left_on_floor', 'PLATE covers POT with the LID left on the floor'
        else:
            cat, why = 'lid_elsewhere', 'PLATE covers POT while the LID was merely moved off the floor'
        return [Occ(1, 'observed', 'partial', category=cat, reason=why, evidence=ev, **occ)]

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        pl = [p for p in self.placements(x) if p['counter']]
        lid = x.ep.picks(x['lid'])
        if not pl and not lid:
            return d_na('neither task started (no counter placement of PLATE, no LID pick)')
        tp = pl[0]['release'].t if pl else None
        tl = lid[0].t if lid else None
        order = 'plate_first' if tl is None or (tp is not None and tp < tl) else 'lid_first'
        return diag(order, 'order of the two tasks (first PLATE counter release vs first LID pick)',
                    *[e for e in ((pl[0]['release'] if pl else None), (lid[0] if lid else None)) if e is not None],
                    category=order)

    def D02(self, x: X):
        slip = self.slip(x)
        if slip is None:
            return d_na('no E2 slip occurred')
        pick = next((p for p in x.ep.picks(x['lid']) if p.seq > slip.seq), None)
        return d_between(slip, pick, 's from E2 to the LID pick')

    def D03(self, x: X):
        return d_rooms(x, x['route'], 'the route rooms (dining room, kitchen; rooms between are listed as off-route)')

    def D04(self, x: X):
        return d_path(x)

    def D05(self, x: X):
        return d_elapsed(x)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        if self.slip(x) is not None:
            branch = 'E13.slip_substitution'
        else:
            branch = 'E13.shortcut' if self.cover_now(x)['plate'] else None
        return completion_all(x, units, branch, self.case_id)
