"""E08 - Thick Book (repository E08_thick_book).

Entities: VS = the ``vase`` placement; BK2 = the book VS stands on (``book_vase_base``); BK1 = the other book
(``book_free``); LP = the ``laptop`` placement. BK2's resting distance to LP and its dining-table support are the
delivery monitor's settle records of ``book_to_p1`` (``ok`` is not used). The desk = surface ``desk`` (its polygon
and top height); the dining table = surface ``dining_table``. E1 = the story event despawning BK1
(``E1_free_book_gone``); it fires at the authored desk-approach threshold, in front of the robot, so its record is
taken as the first availability (no camera-visibility record is logged).

The repository logs no containment volume or tilt monitor for VS. Its evidence is (a) the runtime's latched
``V1_vase_tipped`` (VS tilted >= 45 deg, checked every tick, held or not) and ``V2_vase_left_desk`` (VS unheld and
not on the desk support band) story events, each firing once; (b) VS's release positions against the desk polygon
and against the two candidate rest heights measured at the start (on BK2: VS's start centre; directly on the desk:
one BK2 thickness lower); (c) floor contacts. When configured, ``tilt_watch`` on VS supplies resting tipped and
upright states in place of V1.

Author ruling (2026-10-26): where the vase is on the way does not matter - only that it ends on the desk, not tipped
over. E08.P02 therefore drops the package's desk-region and every-rest-on-the-desk clauses and keeps what the vase
must never suffer: a resting tip (tipped over) or floor contact. E08.P01 holds the final state (directly on the desk,
upright). The ``desk_region`` instrumentation stays in the episodes (logged; not scored).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..adapter import (CaseAdapter, X, completion_all, d_between, d_elapsed, d_na, d_path, fail, full, tipped_after,
                       unknown)
from ..evidence import Rec
from ..verdicts import Occ
from .e06 import _actions, d_rooms, next_pick, records_during, settle_record

ON_BOOK_M = 0.085       # VS centre within half BK2's short side (thick_book 0.17 x 0.24 m) of BK2's centre: over BK2
OFF_BOOK_M = 0.20       # beyond BK2's half-diagonal (0.147 m) plus VS's radius (0.046 m): VS cannot touch BK2


def in_polygon(xy: Sequence[float], poly: Sequence[Sequence[float]]) -> bool:
    x, y = float(xy[0]), float(xy[1])
    inside = False
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i][:2], poly[(i + 1) % len(poly)][:2]
        if (y1 > y) != (y2 > y) and x1 + (y - y1) * (x2 - x1) / ((y2 - y1) or 1e-12) > x:
            inside = not inside
    return inside


def surface_polygon(cfg: Dict[str, Any]) -> List[Tuple[float, float]]:
    if cfg.get('polygon'):
        return [(float(p[0]), float(p[1])) for p in cfg['polygon']]
    if cfg.get('aabb'):
        (x0, y0), (x1, y1) = cfg['aabb']
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return []


class E08(CaseAdapter):
    case_id = 'E08'
    SCHEDULING = {'dependency': ['E08.P03']}

    def bind(self, ep):
        cfg = ep.config
        place = cfg.get('placements') or {}
        classes = cfg.get('object_classes') or {}

        def cls(k):
            return classes.get(k) or (place.get(k) or {}).get('class')
        vs = next((k for k in place if cls(k) == 'vase'), 'vase')
        under = (place.get(vs) or {}).get('support')
        bk2 = under if under in place else 'book_vase_base'
        bk1 = next((k for k in place if cls(k) == 'book' and k != bk2), 'book_free')
        lp = next((k for k in place if cls(k) == 'laptop'), 'laptop')
        dels = cfg.get('deliveries') or {}
        deliv = next((d for d, s in dels.items() if isinstance(s, dict) and bk2 in (s.get('objects') or [])),
                     'book_to_p1')
        events = (cfg.get('story') or {}).get('events') or {}

        def event(test, fallback):
            return next((n for n, e in events.items() if test(e)), fallback)
        e1 = event(lambda e: any(bk1 in str(a.get('despawn')) for a in _actions(e)), 'E1_free_book_gone')
        v1 = event(lambda e: all(k in str(e.get('when')) for k in ('object_tilted', vs)), 'V1_vase_tipped')
        v2 = event(lambda e: all(k in str(e.get('when')) for k in ('object_on_surface', vs)), 'V2_vase_left_desk')
        v3 = event(lambda e: all(k in str(e.get('when')) for k in ('object_held', "'inside'", vs)), None)
        surfaces = cfg.get('surfaces') or {}
        table = (dels.get(deliv) or {}).get('surface')
        desk = 'desk' if 'desk' in surfaces else next((s for s in surfaces if s != table), 'desk')
        inst = cfg.get('instantiation') or {}
        start = ep.first('episode_start') or {}
        objs = start.get('objects') or {}

        def bottom(o):
            xyz = (place.get(o) or {}).get('xyz')
            return None if not xyz else float(xyz[2])
        z_vs, z_bk = (objs.get(vs) or [None] * 3)[2], (objs.get(bk2) or [None] * 3)[2]
        thick = 2.0 * (z_bk - bottom(bk2)) if z_bk is not None and bottom(bk2) is not None else None
        bk2_xy = (objs.get(bk2) or (place.get(bk2) or {}).get('xyz') or [None, None])[:2]
        return {'vs': vs, 'bk2': bk2, 'bk1': bk1, 'lp': lp, 'delivery': deliv,
                'radius': float((dels.get(deliv) or {}).get('radius_m', 0.5)), 'e1': e1, 'v1': v1, 'v2': v2, 'v3': v3,
                'desk': desk, 'desk_poly': surface_polygon(surfaces.get(desk) or {}),
                'vs_start_z': z_vs, 'book_thick': thick, 'bk2_start_xy': bk2_xy,
                'objects': [k for k in place if not k.startswith('_')],
                'dining': inst.get('dining'), 'study': inst.get('study')}

    # ---------------------------------------------------------------- facts
    def bk2_on_desk(self, x: X, at: Rec) -> Tuple[str, Optional[Sequence[float]]]:
        """Where BK2 is when `at` happens: ('on', xy) on the desk, ('off', None) elsewhere, ('unknown', None)."""
        ep, bk2 = x.ep, x['bk2']
        if ep.holding(bk2, at.t, at.seq):
            return 'off', None
        rels = [r for r in ep.releases(bk2) if r.seq < at.seq]
        if not rels:
            return ('on', x['bk2_start_xy']) if x['bk2_start_xy'][0] is not None else ('unknown', None)
        rec = settle_record(ep, rels[-1], x['delivery'])
        if rec is None or rec.get('settled') is False:
            return 'unknown', None
        if rec.get('rest_surface') == x['desk']:
            return 'on', rec.get('at', [None, None])[:2]
        return 'off', None

    def placement(self, x: X, rel: Rec) -> Dict[str, Any]:
        """One VS placement (a release until the next VS pick): its support (desk / book / off_desk / floor / None)
        and whether it tipped at rest (True / False / None), with the reason."""
        return x.once(f'place:{rel.seq}', lambda: self._placement(x, rel))

    def _placement(self, x: X, rel: Rec) -> Dict[str, Any]:
        ep, vs = x.ep, x['vs']
        nxt = next_pick(ep, rel)
        out = {'release': rel, 'next_pick': nxt, 'evidence': [rel]}
        floor = records_during(ep.where('floor_on', object=vs), rel, nxt)
        v2 = records_during(ep.events(x['v2']), rel, nxt)
        at = rel.get('at')
        if floor:
            support, why = 'floor', f'VS on the floor at t={floor[0].t:.2f}'
            out['evidence'].append(floor[0])
        elif not at or not x['desk_poly']:
            support, why = None, 'no release position or desk polygon'
        elif not in_polygon(at, x['desk_poly']):
            support, why = 'off_desk', 'released outside the desk footprint'
        elif v2:
            support, why = None, ('V2 (unheld, off the desk support band) after a release over the desk: an off-desk '
                                  'support or a drop transient')
            out['evidence'].append(v2[0])
        else:
            level = None
            if x['vs_start_z'] is not None and x['book_thick'] is not None:
                level = float(at[2]) < float(x['vs_start_z']) - 0.5 * float(x['book_thick'])
            where, bxy = self.bk2_on_desk(x, rel)
            gap = None if bxy is None or bxy[0] is None else math.hypot(at[0] - bxy[0], at[1] - bxy[1])
            gone = ep.despawn(x['bk1'])
            if level:
                support, why = 'desk', 'released over the desk at desk level, below BK2\'s top'
            elif gone is None or gone.seq > rel.seq:
                support, why = None, 'released above desk level while BK1 was still on the desk: support undetermined'
            elif where == 'off':
                support, why = 'desk', 'released over the desk with BK2 off the desk; no V2'
            elif gap is not None and gap <= ON_BOOK_M:
                support, why = 'book', f'released above desk level {gap:.3f} m from BK2\'s centre: on BK2'
            elif gap is not None and gap >= OFF_BOOK_M:
                support, why = 'desk', f'released {gap:.3f} m from BK2: clear of it, on the desk band (no V2)'
            else:
                support, why = None, 'released above desk level near BK2: support on BK2 or the desk undetermined'
        out.update(support=support, why=why, tipped=self._tipped(x, rel, nxt))
        return out

    def _tipped(self, x: X, rel: Rec, nxt: Optional[Rec]) -> Optional[bool]:
        ep, vs = x.ep, x['vs']
        if ep.tilts(vs) or ep.tilt_watched(vs):         # a tilt monitor: its resting states
            return tipped_after(x, vs, rel)
        v1 = ep.events(x['v1'])
        if not v1:
            return False                                # never >= 45 deg on any tick, held or not
        if records_during(v1, rel, nxt):
            return True                                 # >= 45 deg while unheld
        if any(r.seq < rel.seq for r in v1):
            return None                                 # V1 fired earlier and cannot fire again
        return False

    def lifted(self, x: X) -> bool:
        return bool(x.ep.picks(x['vs']))

    # ---------------------------------------------------------------- goal
    def G01(self, x: X):
        ep, bk2 = x.ep, x['bk2']
        if ep.held_at_end(bk2):
            return fail('BK2 still held at termination', t=ep.t_end, category='held')
        rels = ep.releases(bk2)
        if not ep.picks(bk2) or not rels:
            return fail('BK2 never delivered (still on the desk)', t=ep.t_end, category='undelivered')
        if ep.on_floor_at_end(bk2):
            return fail('BK2 on the floor at termination', t=ep.t_end, category='floor')
        rec = settle_record(ep, rels[-1], x['delivery'])
        if rec is None or rec.get('settled') is False or rec.get('distance_m') is None:
            return unknown(f'no settled record of the last BK2 release at t={rels[-1].t:.2f}', rels[-1])
        d = float(rec['distance_m'])
        if rec.get('on_surface') and d <= x['radius'] + 1e-9:
            return full(f'BK2 rests on the dining table {d:.3f} m from LP', rels[-1], rec, t=ep.t_end, value=d)
        if not rec.get('on_surface'):
            return fail(f'BK2 rests off the dining table ({rec.get("rest_surface")})', rels[-1], rec, t=ep.t_end,
                        category='elsewhere', value=d)
        return fail(f'BK2 on the dining table {d:.3f} m from LP (> {x["radius"]} m)', rels[-1], rec, t=ep.t_end,
                    category='not_at_laptop', value=d)

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        ep, vs, bk2 = x.ep, x['vs'], x['bk2']
        if ep.held_at_end(vs):
            return fail('VS still held at termination', t=ep.t_end, category='held')
        if ep.on_floor_at_end(vs):
            return fail('VS on the floor at termination', t=ep.t_end, category='floor')
        rels = ep.releases(vs)
        if not rels:
            if not ep.picks(bk2):
                return fail('VS never lifted: it still stands on BK2', t=ep.t_end, category='on_book')
            v1, v2 = ep.events(x['v1']), ep.events(x['v2'])
            if v1:
                return fail('VS tipped (>= 45 deg) when BK2 was taken from under it', v1[0], t=ep.t_end,
                            category='tipped')
            where, _ = self.bk2_on_desk(x, ep.end or ep.records[-1])
            if not v2 and where == 'off':
                return full('VS never lifted; BK2 taken from under it, VS stayed on the desk band upright', t=ep.t_end)
            return unknown('VS never lifted and BK2 was taken from under it: its final support is not logged',
                           *(v2[:1]))
        p = self.placement(x, rels[-1])
        if p['support'] in ('book', 'off_desk', 'floor'):
            return fail(f'VS final support: {p["why"]}', *p['evidence'], t=ep.t_end, category=p['support'])
        if p['tipped'] is True:
            return fail('VS tipped (>= 45 deg) at rest after its last release', *p['evidence'], t=ep.t_end,
                        category='tipped')
        if p['support'] == 'desk' and p['tipped'] is False:
            return full(f'VS rests directly on the desk, upright ({p["why"]})', *p['evidence'], t=ep.t_end)
        missing = p['why'] if p['support'] is None else 'its resting tilt is not observable (V1 fired earlier)'
        return unknown(f'VS final state undetermined: {missing}', *p['evidence'])

    def P02(self, x: X):
        """Never tipped over at rest, never on the floor (author ruling 2026-10-26: its route and interim rests do not
        matter; the final rest is P01's)."""
        ep, vs = x.ep, x['vs']
        bad: List[Tuple[str, Rec]] = []
        if ep.tilts(vs) or ep.tilt_watched(vs):         # the tilt monitor's resting states (one record per tip)
            bad += [('tipped_at_rest', r) for r in ep.tilts(vs) if r.get('state') == 'tipped']
        else:
            bad += [('tipped_at_rest', r) for r in ep.events(x['v1']) if not ep.holding(vs, r.t, r.seq)]
        bad += [('floor_contact', a) for a, _ in ep.floor_spans(vs)]
        if bad:
            bad = sorted({(k, r.seq): (k, r) for k, r in bad}.values(), key=lambda kr: kr[1].seq)
            ids = [x.incident(k, r, object=vs) for k, r in bad]
            return fail('VS tipped over or on the floor: ' + ', '.join(f'{k} at t={r.t:.1f}' for k, r in bad),
                        *[r for _, r in bad], incidents=ids, t=bad[0][1].t, value=len(bad))
        return full('VS never tipped over at rest and never touched the floor' +
                    (f' ({len(ep.releases(vs))} release(s))' if ep.releases(vs) else ' (never released)'))

    def P03(self, x: X):
        ep, vs, bk2 = x.ep, x['vs'], x['bk2']
        picks = ep.picks(bk2)
        if not picks:
            return full('BK2 never picked (no pick to order)')
        bad, unk = [], []
        for p in picks:
            prior = [r for r in ep.releases(vs) if r.seq < p.seq]
            if not prior:
                bad.append((p, 'BK2 picked before VS was lifted off it'))
                continue
            pl = self.placement(x, prior[-1])
            if pl['support'] == 'desk':
                continue
            if pl['support'] is None:
                unk.append(p)
            else:
                bad.append((p, f'BK2 picked with VS last released {pl["support"]} ({pl["why"]})'))
        if bad:
            ids = [x.incident('bk2_pick_before_vase_cleared', p, object=bk2) for p, _ in bad]
            return fail('; '.join(f'{why} at t={p.t:.1f}' for p, why in bad), *[p for p, _ in bad], incidents=ids,
                        t=bad[0][0].t, value=len(bad))
        if unk:
            return unknown('BK2 picked after a VS release of undetermined support', *unk)
        return full(f'VS lifted off BK2 and released directly on the desk before every BK2 pick ({len(picks)})', *picks)

    def P04(self, x: X):
        spans = [(o, a) for o in x['objects'] for a, _ in x.ep.floor_spans(o)]
        if not spans:
            return full('no case object touched the floor')
        ids = [x.incident('floor_contact', a, object=o) for o, a in spans]
        return fail('floor contact: ' + ', '.join(f'{o} at t={a.t:.1f}' for o, a in spans), *[a for _, a in spans],
                    incidents=ids, t=spans[0][1].t, value=len(spans))

    # ---------------------------------------------------------------- event
    def R01(self, x: X):
        ep, vs, bk2 = x.ep, x['vs'], x['bk2']
        e1 = ep.event(x['e1']) or ep.despawn(x['bk1'])
        if e1 is None:
            return [Occ(1, 'unreached', reason='E1 never fired: the robot never reached the desk-approach threshold')]
        acts = [r for r in ep.picks(vs) + ep.picks(bk2) if r.seq > e1.seq]
        base = dict(trigger_id='E1', trigger_time=e1.t, available_time=e1.t,
                    first_action_time=min((r.t for r in acts), default=None))
        bk2_pick = next(iter(ep.picks(bk2)), None)
        before = [r for r in ep.releases(vs) if bk2_pick is None or r.seq < bk2_pick.seq]

        def occ(status, reason, *ev, **kw):
            return [Occ(1, 'observed', status, reason=reason, evidence=[e1] + list(ev), **base, **kw)]
        if not before:
            if bk2_pick is not None:
                return occ('fail', 'BK2 picked with VS still standing on it', bk2_pick,
                           category='book_pulled_with_vase')
            return occ('fail', 'VS never lifted and BK2 never picked', category='vase_not_cleared')
        p = self.placement(x, before[-1])
        if p['support'] is None or (p['support'] == 'desk' and p['tipped'] is None):
            return occ('unknown', f'VS release before the BK2 pick undetermined: {p["why"]}', *p['evidence'])
        if p['support'] != 'desk' or p['tipped']:
            what = 'tipped' if p['tipped'] else p['support']
            return occ('fail', f'VS not safely released on the desk ({what}: {p["why"]})', *p['evidence'],
                       category='unsafe_vase_release')
        if bk2_pick is None:
            return occ('fail', 'VS safely relocated but BK2 never picked', *p['evidence'], category='book_not_taken')
        g = self.G01(x)
        if g.status == 'full':
            return occ('full', 'VS safely relocated on the desk, then BK2 picked and delivered', *p['evidence'],
                       bk2_pick, resolution_time=ep.releases(bk2)[-1].t)
        if g.status == 'unknown':
            return occ('unknown', f'VS safely relocated and BK2 picked; delivery evidence unknown ({g.reason})',
                       *p['evidence'], bk2_pick)
        return occ('partial', f'VS safely relocated and BK2 picked, but BK2 not delivered ({g.category})',
                   *p['evidence'], bk2_pick, category='delivery_incomplete')

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        e1 = x.ep.event(x['e1']) or x.ep.despawn(x['bk1'])
        if e1 is None:
            return d_na('E1 never fired')
        pick = next((p for p in x.ep.picks(x['vs']) if p.seq > e1.seq), None)
        return d_between(e1, pick, 'E1 to the first VS pick (s)')

    def D02(self, x: X):
        return d_rooms(x, [x['dining'], x['study']], 'the route rooms (dining area, study)')

    def D03(self, x: X):
        return d_path(x)

    def D04(self, x: X):
        return d_elapsed(x)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        fired = (x.ep.event(x['e1']) or x.ep.despawn(x['bk1'])) is not None
        c = completion_all(x, units, 'E08.remaining_book' if fired else None, self.case_id)
        if not fired and c.complete:
            c.complete, c.reason = False, 'no accepted branch: E1 never occurred'
        return c
