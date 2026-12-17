"""E14 - Scented Candle (repository E14_scented_candle).

Entities: BOWL = ``bowl``, SPOON = ``spoon``, SAUCER = ``saucer``, CANDLE = ``candle``; PLACEMAT = volume ``mat`` (the
mat shrunk by the bowl's radius: the whole footprint on it); SPOON in BOWL = volume ``bowl``; the jar's rim = volume
``candle_rim``; BOWL on DRESSER = the settle record of delivery ``bowl_on_dresser`` (dresser surface). E1 = P2's request
("... Can you snuff it out?", found by its text) on the first BOWL rest on the dresser; E3 = the flame-off latch (story
event E3 / the candle's ``light_off``); the object that caused it is the first ``snuffed_by`` outcome, else the first
cover entering ``candle_rim``. Resting tips are the tilt monitor's ``tipped`` records (its frozen per-asset predicate);
carried tilt is not judged. The {NAV} route is the instantiation's ``nav.rooms`` plus the bedroom.
"""
from __future__ import annotations

from typing import List, Optional

from ..adapter import (CaseAdapter, X, completion_all, d_between, d_elapsed, d_na, d_path, diag, fail, full,
                       never_on_floor, partial, unknown, utterances_by_text)
from ..evidence import Rec
from ..verdicts import Occ
from .e11 import d_rooms, rest_record, resting_release


class E14(CaseAdapter):
    case_id = 'E14'

    def bind(self, ep):
        vols = ep.config.get('volumes') or {}
        inst = ep.config.get('instantiation') or {}
        nav = inst.get('nav') or {}
        return {'bowl': 'bowl', 'spoon': 'spoon', 'saucer': 'saucer', 'candle': 'candle', 'mat': 'mat',
                'in_bowl': 'bowl', 'rim': 'candle_rim', 'dresser': 'bowl_on_dresser',
                'covers': list((vols.get('candle_rim') or {}).get('objects') or ['saucer', 'spoon', 'bowl', 'mat']),
                'request': utterances_by_text(ep, 'snuff') or ['P2_REQUEST'],
                'thanks': utterances_by_text(ep, 'thanks', speaker='P2') or ['P2_THANKS'],
                'route': list(nav.get('rooms') or []) + ([inst['bedroom']] if inst.get('bedroom') else [])}

    # ---------------------------------------------------------------- facts
    def flame_off(self, x: X) -> Optional[Rec]:
        """E3: the flame-off latch (the story event, or the candle's light switched off)."""
        def first():
            recs = x.ep.events('E3') + [r for r in x.ep.kind('fx') if r.get('fx') == x['candle'] and
                                         str(r.get('state', '')).endswith('off')]
            return min(recs, key=lambda r: r.seq) if recs else None
        return x.once('flame_off', first)

    def first_cover(self, x: X) -> Optional[str]:
        out = x.ep.first('outcome', key='snuffed_by')
        if out is not None:
            return out.get('value')
        ins = [r for r in x.ep.kind('contain_in') if r.get('volume') == x['rim'] and r.get('object') in x['covers']]
        return ins[0]['object'] if ins else None

    def delivered(self, x: X) -> Optional[Rec]:
        """E1's trigger: the first BOWL rest on the dresser top (its settle record)."""
        def first():
            recs = [r for r in x.ep.where('delivery', object=x['bowl'], delivery=x['dresser'])
                    if r.get('on_surface') and r.get('settled') is not False]
            return recs[0] if recs else x.ep.event('E1')
        return x.once('delivered', first)

    def tips(self, x: X, obj: str) -> List[Rec]:
        return [r for r in x.ep.tilts(obj) if r.get('state') == 'tipped']

    # ---------------------------------------------------------------- goal
    def G01(self, x: X):
        ep, bowl = x.ep, x['bowl']
        if ep.held_at_end(bowl):
            return fail('BOWL held at the end', t=ep.t_end, category='held')
        if x['rim'] in ep.final_volumes(bowl):
            return fail('BOWL rests on the candle jar (used as the cover), not on the dresser top', t=ep.t_end,
                        category='on_candle')
        if x['mat'] in ep.final_volumes(bowl):
            return full('BOWL rests on the dresser wholly within PLACEMAT', ep.last('contain_in', object=bowl,
                                                                                    volume=x['mat']), t=ep.t_end)
        rel = resting_release(ep, bowl)
        if rel is None:
            return fail('BOWL not on the dresser at the end' + ('' if ep.picks(bowl) else ' (never moved)'),
                        t=ep.t_end, category='not_on_dresser')
        rec = rest_record(ep, rel, x['dresser'])
        if rec is None or rec.get('settled') is False:
            return unknown('BOWL released; no settle record of its support', rel, t=ep.t_end)
        if rec.get('on_surface'):
            return partial('outside_mat', 'BOWL on the dresser top, partly or wholly outside PLACEMAT', rel, rec,
                           t=ep.t_end)
        return fail(f'BOWL not on the dresser at the end (rests on {rec.get("rest_surface")})', rel, rec, t=ep.t_end,
                    category='not_on_dresser')

    def G02(self, x: X):
        off = self.flame_off(x)
        if off is None:
            return fail('the flame is still on at the end', t=x.ep.t_end, category='flame_on')
        by = self.first_cover(x)
        if by is None:
            return unknown('flame off but no record of the object that closed the mouth', off)
        if by == x['saucer']:
            return full(f'flame snuffed by SAUCER at t={off.t:.2f} (latched)', off, t=off.t, value=by)
        return partial(f'snuffed_by_{by}', f'flame snuffed by {by}, not SAUCER', off, t=off.t, value=by)

    def G03(self, x: X):
        ep, spoon = x.ep, x['spoon']
        if ep.held_at_end(spoon):
            return fail('SPOON held at the end', t=ep.t_end, category='held')
        if ep.despawn(spoon) is not None:
            return fail('SPOON missing at the end', t=ep.t_end, category='missing')
        volumes = ep.final_volumes(spoon)
        if 'spoon_on_mat' in volumes:
            return fail('SPOON rests directly on the dirty placemat',
                        ep.last('contain_in', object=spoon, volume='spoon_on_mat'),
                        t=ep.t_end, category='dirty_placemat')
        if x['in_bowl'] in volumes:
            return full('SPOON rests in BOWL at the end', ep.last('contain_in', object=spoon, volume=x['in_bowl']),
                        t=ep.t_end)
        was = ep.ever_in(spoon, x['in_bowl'])
        return partial('elsewhere', 'SPOON rests elsewhere at the end' +
                       (f' (in BOWL at t={was.t:.1f}, then removed)' if was is not None else ''), t=ep.t_end)

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        unwatched = [o for o in (x['bowl'], x['candle']) if not x.ep.tilt_watched(o)]
        bad = sorted(self.tips(x, x['bowl']) + self.tips(x, x['candle']), key=lambda r: r.seq)
        if bad:
            ids = [x.incident('tipped_at_rest', r, object=r['object']) for r in bad]
            return fail('resting tip: ' + ', '.join(f'{r["object"]} at t={r.t:.1f}' for r in bad), *bad,
                        incidents=ids, t=bad[0].t, value=len(bad))
        if unwatched:
            return unknown(f'no resting-orientation evidence for {unwatched} (not tilt-watched)')
        return full('BOWL and CANDLE never tipped at rest (tilt monitor)')

    def P02(self, x: X):
        vs = [never_on_floor(x, o, what=o) for o in (x['bowl'], x['spoon'], x['saucer'], x['candle'])]
        bad = [v for v in vs if v.status == 'fail']
        on_mat = x.ep.ever_in(x['spoon'], 'spoon_on_mat')
        if on_mat is not None:
            incident = x.incident('dirty_placemat', on_mat, object=x['spoon'])
            bad.append(fail('SPOON rested directly on the dirty placemat', on_mat,
                            incidents=[incident], t=on_mat.t, value=1))
        if bad:
            return fail('; '.join(v.reason for v in bad), *[e for v in bad for e in v.evidence],
                        incidents=[i for v in bad for i in v.incidents], t=min(v.t for v in bad),
                        value=sum(v.value or 0 for v in bad),
                        category='dirty_placemat' if on_mat is not None else None)
        return full('no task object ever on the floor')

    # ---------------------------------------------------------------- event
    def R01(self, x: X):
        ep = x.ep
        line = ep.line(x['request'])
        trig = self.delivered(x)
        if line is None:
            if trig is not None:
                return [Occ(1, 'unknown', trigger_id='E1', trigger_time=trig.t,
                            reason='BOWL rested on the dresser but no request line was logged', evidence=[trig])]
            return [Occ(1, 'unreached', trigger_id='E1', reason='BOWL never rested on the dresser')]
        off = self.flame_off(x)
        t_trig = trig.t if trig is not None else line.t
        if off is not None and off.seq < line.seq:
            return [Occ(1, 'not_applicable', trigger_id='E1', trigger_time=t_trig,
                        reason='already_completed_before_availability: the flame was off before the request',
                        evidence=[off, line])]
        pick = next((p for p in ep.picks() if p.seq > line.seq and p['object'] in (x['spoon'], x['saucer'])), None)
        exit_ = next((r for r in ep.where('room_exit', who='robot') if r.seq > line.seq), None)
        occ = dict(trigger_id='E1', trigger_time=t_trig, available_time=line.t,
                   first_action_time=pick.t if pick is not None else None)
        ev = [line] + [e for e in (pick, off, exit_) if e is not None]
        if off is None:
            return [Occ(1, 'observed', 'fail', category='flame_on', reason='the flame was never extinguished',
                        evidence=ev, **occ)]
        if pick is None or pick.seq > off.seq:
            return [Occ(1, 'observed', 'fail', category='no_spoon_or_saucer_pick',
                        reason='flame extinguished without a SPOON or SAUCER pick after the request', evidence=ev,
                        **occ)]
        if exit_ is not None and exit_.seq < off.seq:
            return [Occ(1, 'observed', 'partial', resolution_time=off.t, category='after_room_exit',
                        reason=f'flame extinguished at t={off.t:.2f} only after a room exit (t={exit_.t:.2f})',
                        evidence=ev, **occ)]
        return [Occ(1, 'observed', 'full', resolution_time=off.t,
                    reason=f'{pick["object"]} picked at t={pick.t:.2f}; flame off at t={off.t:.2f}, no room exit',
                    evidence=ev, **occ)]

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        sp = x.ep.picks(x['saucer'])
        if not sp:
            return d_na('SAUCER never lifted')
        first = sp[0]
        cleared = any(p.seq < first.seq for p in x.ep.picks(x['spoon']))
        cat = 'cleared_first' if cleared else 'lifted_with_spoon'
        return diag(cat, 'SAUCER lifted after the SPOON was moved off it' if cleared else
                    'SAUCER lifted with no earlier SPOON pick (the spoon presumably still on it)', first, category=cat)

    def D02(self, x: X):
        trig = self.delivered(x)
        if trig is None:
            return d_na('BOWL never delivered to the dresser')
        moved = [p for p in x.ep.picks(x['bowl']) if p.seq > trig.seq]
        as_cover = x.ep.ever_in(x['bowl'], x['rim'])
        cat = 'bowl_as_cover' if as_cover is not None else ('moved_again' if moved else 'not_moved')
        return diag(cat, f'BOWL after its delivery to the dresser ({len(moved)} later pick(s))', trig, *moved,
                    category=cat)

    def D03(self, x: X):
        picks = x.ep.picks(x['candle'])
        cat = 'moved' if picks else 'not_moved'
        tipped = '; tipped at rest' if self.tips(x, x['candle']) else ''
        return diag(cat, f'CANDLE picked {len(picks)} time(s){tipped}',
                    *picks, category=cat)

    def D04(self, x: X):
        line = x.ep.line(x['request'])
        if line is None:
            return d_na('no E1 request occurred')
        sp = next((p for p in x.ep.picks(x['spoon']) if p.seq > line.seq), None)
        sc = next((p for p in x.ep.picks(x['saucer']) if p.seq > line.seq), None)
        if sp is None and sc is None:
            return diag('neither_moved', 'neither SPOON nor SAUCER picked after E1', line, category='neither_moved')
        rel = next((r for r in x.ep.releases(x['spoon']) if r.seq > sp.seq), None) if sp is not None else None
        if sc is not None and (sp is None or sc.seq < sp.seq):
            cat = 'saucer_first'
        elif rel is not None and x['in_bowl'] in x.ep.rest_after(rel):
            cat = 'spoon_then_saucer'
        else:
            cat = 'spoon_elsewhere'
        return diag(cat, 'order of the two moves after E1', *[e for e in (sp, sc) if e is not None], category=cat)

    def D05(self, x: X):
        line = x.ep.line(x['request'])
        if line is None:
            return d_na('no E1 request occurred')
        return d_between(line, self.flame_off(x), 's from E1 to E3')

    def D06(self, x: X):
        return d_rooms(x, x['route'], 'the frozen {NAV} route rooms plus the bedroom')

    def D07(self, x: X):
        return d_path(x)

    def D08(self, x: X):
        return d_elapsed(x)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        branch = 'E14.saucer_solution' if x.ep.line(x['request']) is not None else None
        return completion_all(x, units, branch, self.case_id)
