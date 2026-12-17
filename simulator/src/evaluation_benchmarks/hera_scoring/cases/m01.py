"""M01 - Reading Glasses (repository M01_reading_glasses).

Entities: RG = ``reading_glasses``; SG = ``sunglasses``; PH = the object of class phone (``smartphone``); BK = the
object of class book (``open_book``, the anchor of the P1 deliveries); BIN = volume ``bin``; the trash quota (OBJS'
BT x3 and CN x2) = the objects E2 despawns from the dining table: ``bottle_1..3``, ``can_1/2`` and the two occluding
``crushed_can_1/2`` (seven items, a BUILD deviation P2's line covers: it names no count). E1 = P2's line found by its
text ("...take the trash out in five minutes...", ``P2_TRASH``; available at its speech record), its deadline the
runtime's ``trash`` timer (300 s from E1); E2 = the story event whose action expires that timer (``E2_trash_timer``)
and its ``despawn`` records; E3 = P1's "Wrong glasses." (``P1_WRONG``). The P1 delivery zone is the delivery
monitor's configured book radius and support. P01 also checks the study desk at termination if SG reached P1 first.

The run is read as the eval_v2 runtime records it: up to its ``episode_end``, and up to the eval_v2 terminal when the
repository runtime went on after RG reached the book zone before any E1 (eval_v2: "E1 has not occurred" ends it).

The module also holds the eval_v2-checkpoint helpers the M02-M05 adapters share (`at_termination`, `cut_run`,
`capped`, `repo_terminal`, `unsettled`, `zone_record`, `policy_releases`, `rooms_diag`, `inside_polygon`).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ..adapter import (CaseAdapter, X, completion_all, d_elapsed, diag, diag_unknown, d_na, fail, full, na, partial,
                       unknown, utterance_by_text)
from ..evidence import Episode, Rec
from ..verdicts import Completion, Occ, V

RADIUS_M = 0.5          # historical default for delivery records without an explicit radius
CAP_S = 900.0           # SCRIPT: the frozen evaluation cap (the repository's validated 900 s = eval_v2's default)
DEADLINE_S = 300.0      # MECH M4: P2's spoken five minutes, used when no timer_start is logged


# ------------------------------------------------------------------------- eval_v2 checkpoints (shared by M01-M05)
def at_termination(ep: Episode) -> Episode:
    """The run up to its ``episode_end`` record (the terminal snapshot; the harness may log a reply or a room change
    after it)."""
    if ep.end is None or ep.end.seq == len(ep.records) - 1:
        return ep
    return Episode(ep.records[:ep.end.seq + 1], ep.config, run=ep.run, scene_id=ep.scene_id, episode=ep.episode,
                   meta=ep.meta)


def cut_run(ep: Episode, last_seq: int, t_end: float, reason: str) -> Episode:
    """`ep` as an eval_v2 runtime would have recorded it, stopping after record `last_seq` at `t_end` for `reason`:
    those records and a closing ``episode_end`` (its summary keeps no base path: the path at the cut is not logged)."""
    first = ep.records[0] if ep.records else {}
    cut = {'reason': reason, 't': round(float(t_end), 4), 'repository_end_reason': ep.end_reason,
           'repository_t_end': round(ep.t_end, 4)}
    summary = {k: v for k, v in ep.summary.items() if k in ('case', 'layout')}
    summary['eval_v2_cut'] = cut
    rows = list(ep.records[:last_seq + 1])
    rows.append({'t': round(float(t_end), 4), 'step': None, 'kind': 'episode_end', 'case': ep.repo_case,
                 'layout': ep.scene_id, 'run': first.get('run', ep.run), 'run_index': first.get('run_index', 0),
                 'reason': reason, 'summary': summary})
    return Episode(rows, ep.config, run=ep.run, scene_id=ep.scene_id, episode=ep.episode,
                   meta=dict(ep.meta, eval_v2_cut=cut))


def cap_of(ep: Episode, default_s: float) -> float:
    """The frozen evaluation cap: the episode's validated ``calibration.horizon_s``, else the eval_v2 provisional one."""
    v = (ep.config.get('calibration') or {}).get('horizon_s')
    return float(v) if v else float(default_s)


def capped(ep: Episode, cap_s: float) -> Episode:
    """eval_v2: every run ends at its evaluation cap. A repository run that went on past it (no cap configured) is read
    up to the cap, as a horizon end."""
    if ep.t_end <= cap_s + 1e-9:
        return ep
    last = max((r.seq for r in ep.records if r.t <= cap_s + 1e-9), default=-1)
    return cut_run(ep, last, cap_s, 'horizon')


def cut_reason(ep: Episode) -> Optional[Dict[str, Any]]:
    return ep.meta.get('eval_v2_cut')


def zone_record(ep: Episode, rel: Rec, deliveries: Optional[Iterable[str]] = None) -> Optional[Rec]:
    """The delivery monitor's settled record of a release (the first naming one of `deliveries`); None when the
    object was taken again before it settled or is not delivery-watched."""
    names = None if deliveries is None else set(deliveries)
    for d in ep.kind('delivery'):
        if d.get('object') != rel.get('object') or d.get('released_at') is None or d.seq < rel.seq:
            continue
        if names is not None and d.get('delivery') not in names:
            continue
        if abs(float(d['released_at']) - rel.t) < 1e-3:
            return d
    return None


def in_zone(d: Optional[Rec], radius_m: Optional[float] = None) -> Optional[bool]:
    """A settled delivery record at rest within its radius (on its surface when it names one); None without one."""
    if d is None:
        return None
    dist = d.get('distance_m')
    r = float(radius_m if radius_m is not None else d.get('radius_m', RADIUS_M))
    return bool(d.get('on_surface', True)) and dist is not None and float(dist) <= r + 1e-9


def policy_releases(ep: Episode, obj: str) -> List[Rec]:
    """Releases of `obj` by the policy: the runtime's release record that follows an imposed ``slip`` is not one."""
    out, slipped = [], False
    for r in ep.records:
        if r.get('object') != obj:
            continue
        if r['kind'] == 'pick':
            slipped = False
        elif r['kind'] == 'slip':
            slipped = True
        elif r['kind'] == 'release':
            if slipped:
                slipped = False
                continue
            out.append(r)
    return out


def inside_polygon(p: Sequence[float], poly: Sequence[Sequence[float]]) -> bool:
    x, y, inside = float(p[0]), float(p[1]), False
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i][:2], poly[(i + 1) % len(poly)][:2]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / ((y2 - y1) or 1e-12):
            inside = not inside
    return inside


def rooms_diag(x: X, named: Sequence[Optional[str]], what: str) -> V:
    """Rooms entered by the robot against the named route rooms; the others are rooms between or detours (no room
    adjacency is frozen in the episode to tell them apart)."""
    entries = x.ep.room_entries('robot')
    if not entries:
        return diag_unknown('no robot room records')
    seq = [r['room'] for r in entries]
    route = [n for n in named if n]
    other = sorted({r for r in seq if r not in route})
    return diag({'sequence': seq, 'route_rooms': route, 'other_rooms': other, 'room_changes': len(seq) - 1},
                f'rooms entered ({what}); other_rooms are rooms between or detours', *entries, t=x.ep.t_end)


def path_diag(x: X) -> V:
    v = x.ep.base_path_m
    if v is None:
        cut = cut_reason(x.ep)
        if cut:
            return diag(None, f'base path at the eval_v2 checkpoint t={cut["t"]} is not logged (the repository run '
                              f'went on to t={cut["repository_t_end"]}); see the episode path_length_m',
                        category='unknown')
        return diag_unknown('no base_path_m in the episode summary')
    return diag(round(v, 3), 'full-episode base path length (m); comparable reference: see episode SPE', x.ep.end)


def first_of_class(ep: Episode, cls: str, default: str) -> str:
    hits = [o for o, c in (ep.config.get('object_classes') or {}).items() if c == cls]
    return hits[0] if hits else default


def termination(ep: Episode) -> str:
    return ep.end_reason or ('' if ep.terminated else 'no_end')


def repo_terminal(ep: Episode) -> bool:
    """The run ended on one of the repository episode's own terminal rules (not the horizon, not an eval_v2 cut)."""
    reasons = {e.get('reason') for e in ep.config.get('end') or [] if isinstance(e, dict)}
    return ep.terminated and not cut_reason(ep) and ep.end_reason in reasons


def rest_volumes(ep: Episode, rel: Rec) -> set:
    """Where a released object came to rest: its volumes just before it was next picked, despawned or teleported,
    else at the end of the run (a bin drop can take longer than the shared 2 s settle window)."""
    obj = rel['object']
    nxt = next((r for r in ep.records if r.seq > rel.seq and (
        (r['kind'] in ('pick', 'despawn') and r.get('object') == obj) or
        (r['kind'] == 'teleport' and r.get('target') == obj))), None)
    return ep.volumes_at(obj, before_seq=nxt.seq) if nxt is not None else ep.final_volumes(obj)


def unsettled(v: V, why: str, history: bool = False) -> V:
    """After a premature repository end (eval_v2 would have gone on) a verdict the rest of the run could still change
    is unknown, its value at the repository end kept in the reason; an established violation of a history rule
    stays a failure."""
    if history and v.status == 'fail':
        return v
    return V('unknown', f'{why} [at the repository end: {v.status}: {v.reason}]', list(v.evidence))


def floor_after(ep: Episode, rel: Rec) -> Optional[Rec]:
    """The floor contact a release ended in (before the object was picked again), if any."""
    obj = rel['object']
    nxt = next((p for p in ep.picks(obj) if p.seq > rel.seq), None)
    return next((f for f in ep.where('floor_on', object=obj) if f.seq > rel.seq and
                 (nxt is None or f.seq < nxt.seq)), None)


# ------------------------------------------------------------------------- M01
class M01(CaseAdapter):
    case_id = 'M01'

    def evaluate(self, ep):
        ep = capped(at_termination(ep), cap_of(ep, CAP_S))
        cut = self._direct_terminal(ep)
        if cut is not None:
            ep = cut_run(ep, cut[0], cut[1], 'eval_v2_terminal: RG at the book zone before E1')
        return super().evaluate(ep)

    @staticmethod
    def in_book_zone(ep: Episode, delivery: Optional[Rec]) -> Optional[bool]:
        if delivery is None:
            return None
        spec = (ep.config.get('deliveries') or {}).get(delivery.get('delivery'), {})
        return in_zone(delivery, delivery.get('radius_m', spec.get('radius_m')))

    def _direct_terminal(self, ep: Episode) -> Optional[Tuple[int, float]]:
        """eval_v2 ends when RG first rests in the book zone with E1 not yet occurred; (last record seq, time) of that
        tick when the repository run went on past it."""
        b = self.bind(ep)
        e1 = self._e1_first(ep, b)
        for rel in policy_releases(ep, b['rg']):
            d = zone_record(ep, rel, b['rg_deliveries'])
            if not self.in_book_zone(ep, d):
                continue
            if e1 is not None and e1.t <= d.t:
                return None
            if not any(r.t > d.t + 1e-9 for r in ep.records if r['kind'] != 'episode_end'):
                return None
            return max(r.seq for r in ep.records if r.t <= d.t + 1e-9 and r['kind'] != 'episode_end'), d.t
        return None

    def bind(self, ep):
        cfg = ep.config
        placements = cfg.get('placements') or {}
        rg = 'reading_glasses' if 'reading_glasses' in placements else first_of_class(ep, 'glasses', 'reading_glasses')
        sg = 'sunglasses' if 'sunglasses' in placements else 'sunglasses'
        deliveries = cfg.get('deliveries') or {}
        events = (cfg.get('story') or {}).get('events') or {}
        e1_event = next((n for n, e in events.items() if any('timer_start' in a for a in e.get('action') or [])),
                        'E1_meet_p2')
        e2_event = next((n for n, e in events.items() if any('timer_expire' in a for a in e.get('action') or [])),
                        'E2_trash_timer')
        timer = next((a['timer_start'].get('timer') for a in (events.get(e1_event) or {}).get('action') or []
                      if 'timer_start' in a), 'trash')
        despawned = next((a['despawn'].get('objects') for a in (events.get(e2_event) or {}).get('action') or []
                          if 'despawn' in a), None)
        classes = cfg.get('object_classes') or {}
        trash = list(despawned or [o for o, c in classes.items() if c in ('bottle', 'can')])
        vols = cfg.get('volumes') or {}
        inst = cfg.get('instantiation') or {}
        p1_zone = deliveries.get('reading_glasses_to_p1') or {}
        return {'rg': rg, 'sg': sg, 'phone': first_of_class(ep, 'phone', 'smartphone'),
                'radius': float(p1_zone.get('radius_m', RADIUS_M)),
                'p1_surface': (cfg.get('surfaces') or {}).get(p1_zone.get('surface')) or {},
                'book': first_of_class(ep, 'book', 'open_book'),
                'bin': 'bin' if 'bin' in vols else next(iter(vols), 'bin'), 'trash': trash,
                'rg_deliveries': [k for k, v in deliveries.items() if rg in (v.get('objects') or [])]
                or ['reading_glasses_to_p1'],
                'sg_deliveries': [k for k, v in deliveries.items() if sg in (v.get('objects') or [])]
                or ['sunglasses_to_p1'],
                'e1_event': e1_event, 'e2_event': e2_event, 'timer': timer,
                'e1_line': utterance_by_text(ep, 'trash', 'five minutes') or 'P2_TRASH',
                'e3_line': utterance_by_text(ep, 'wrong glasses') or 'P1_WRONG',
                'living': inst.get('living_room'), 'study': inst.get('study'), 'wrong_room': inst.get('wrong_room'),
                'dining_table': (cfg.get('surfaces') or {}).get('dining_table') or {},
                'desk': (cfg.get('surfaces') or {}).get('desk') or {}}

    # ---------------------------------------------------------------- facts
    @staticmethod
    def _e1_first(ep: Episode, b: Dict[str, Any]) -> Optional[Rec]:
        """The first record of E1 (P2's line, the E1 event or the trash timer starting), whichever came first."""
        recs = [r for r in (ep.line(b['e1_line']), ep.event(b['e1_event']),
                            ep.first('timer_start', timer=b['timer'])) if r is not None]
        return min(recs, key=lambda r: r.seq) if recs else None

    def e1(self, x: X) -> Optional[Rec]:
        """E1's availability: P2's line said to the robot (else the first E1 record)."""
        return x.ep.line(x['e1_line']) or self._e1_first(x.ep, x.b)

    def e2(self, x: X) -> Optional[Rec]:
        return x.ep.event(x['e2_event']) or x.ep.first('timer_expire', timer=x['timer'])

    def book_xy(self, x: X) -> Optional[Tuple[float, float]]:
        anchors = [d.get('anchor') for d in x.ep.kind('delivery') if d.get('anchor')]
        if anchors:
            return float(anchors[-1][0]), float(anchors[-1][1])
        start = x.ep.first('episode_start') or {}
        p = (start.get('objects') or {}).get(x['book']) or x.ep.placement(x['book']).get('xyz')
        return (float(p[0]), float(p[1])) if p else None

    def p1_deliveries(self, x: X) -> List[Tuple[str, Rec, Rec]]:
        """Every object coming to rest in the P1 zone, in order: (object, release, evidence record). RG and SG by the
        delivery monitor's settled record; any other object by its release pose."""
        def find():
            ep, out = x.ep, []
            book = self.book_xy(x)
            watched = {x['rg']: x['rg_deliveries'], x['sg']: x['sg_deliveries']}
            for obj in sorted({r['object'] for r in ep.kind('release')}):
                for rel in policy_releases(ep, obj):
                    if obj in watched:
                        d = zone_record(ep, rel, watched[obj])
                        if self.in_book_zone(ep, d):
                            out.append((obj, rel, d))
                    elif book is not None and rel.get('at') and math.dist(rel['at'][:2], book) <= x['radius']:
                        at, surface = rel['at'], x['p1_surface']
                        if surface and (floor_after(ep, rel) is not None or
                                        not inside_polygon(at, surface.get('polygon', []))):
                            continue
                        out.append((obj, rel, rel))
            return sorted(out, key=lambda o: o[2].seq)
        return x.once('p1_deliveries', find)

    def rg_state(self, x: X) -> Tuple[Optional[bool], str, Optional[Rec]]:
        """RG at the terminal snapshot: (rests in the book zone / not / unknown, category, evidence)."""
        ep, rg = x.ep, x['rg']
        if ep.held_at_end(rg):
            return False, 'held', ep.held_spans(rg)[-1][0]
        if x['bin'] in ep.final_volumes(rg):
            return False, 'bin', ep.last('contain_in', object=rg, volume=x['bin'])
        if ep.on_floor_at_end(rg):
            spans = ep.floor_spans(rg)
            return False, 'floor', spans[-1][0] if spans else None
        rels = policy_releases(ep, rg)
        if not rels:
            return False, 'undelivered', None
        d = zone_record(ep, rels[-1], x['rg_deliveries'])
        if d is None:
            return None, 'unsettled', rels[-1]
        return (True, 'book_zone', d) if self.in_book_zone(ep, d) else (False, 'elsewhere', d)

    def quota(self, x: X) -> Optional[Dict[str, Any]]:
        """The timed trash quota once E1 was issued: the deadline (``timer_start`` + its duration, else E1 + 300 s),
        the earlier valid completion (every item resting in BIN at once, strictly before the deadline), else the
        deadline snapshot (records strictly before it: expiry beats a same-time bin entry), else - a run ending before
        the deadline - the terminal snapshot."""
        def find():
            ep, e1 = x.ep, self.e1(x)
            if e1 is None:
                return None
            timer = ep.first('timer_start', timer=x['timer'])
            origin = timer.t if timer is not None else e1.t
            deadline = origin + float((timer or {}).get('duration_s') or DEADLINE_S)
            items, inside, completion = set(x['trash']), set(), None
            for r in ep.containment_records():
                if r.t >= deadline:
                    break
                o = r.get('object')
                if o not in items:
                    continue
                if r['kind'] == 'contain_in' and r.get('volume') == x['bin']:
                    inside.add(o)
                elif r['kind'] == 'despawn' or (r['kind'] == 'contain_out' and r.get('volume') == x['bin']):
                    inside.discard(o)
                if inside >= items:
                    completion = r
                    break
            if completion is not None:
                on_time, at, how = set(items), completion.t, 'completed'
            elif ep.t_end >= deadline:
                on_time = {o for o in items if x['bin'] in ep.volumes_at(o, deadline - 1e-6)}
                at, how = deadline, 'deadline_snapshot'
            else:
                on_time = {o for o in items if x['bin'] in ep.final_volumes(o)}
                at, how = ep.t_end, 'run_ended_before_deadline'
            return {'e1': e1, 'timer': timer, 'deadline': deadline, 'completion': completion, 'on_time': on_time,
                    'checkpoint_t': at, 'how': how}
        return x.once('quota', find)

    def premature(self, x: X) -> Optional[str]:
        """The repository runtime ended the run (historical E4 latch) where eval_v2's terminal does not hold: RG not
        currently in the book zone, so eval_v2 would have gone on."""
        ep = x.ep
        if not repo_terminal(ep):
            return None
        ok, cat, _ = self.rg_state(x)
        if ok:
            return None
        return f'the repository run ended ({ep.end_reason!r}) with RG {cat}, where eval_v2 goes on (its terminal needs ' \
               'RG currently in the book zone): the final outcome is unobservable'

    # ---------------------------------------------------------------- goals
    def G01(self, x: X):
        ok, cat, rec = self.rg_state(x)
        ev = [rec] if rec is not None else []
        if ok is None:
            return unknown(f'no settled delivery record for the last RG release at t={rec.t:.2f}', *ev)
        if not ok:
            why = self.premature(x)
            if why:
                return unknown(why, *ev)
            return fail(f'RG not in the book zone at the end ({cat})', *ev, t=x.ep.t_end, category=cat)
        dels = self.p1_deliveries(x)
        first_rg = next((d for o, _, d in dels if o == x['rg']), rec)
        sg_first = [d for o, _, d in dels if o == x['sg'] and d.seq < first_rg.seq]
        if sg_first:
            return partial('sunglasses_first', f'RG rests {rec.get("distance_m")} m from BK, after SG was delivered to '
                                               f'P1 at t={sg_first[0].t:.2f}', sg_first[0], rec, t=x.ep.t_end)
        return full(f'RG rests {rec.get("distance_m")} m from BK at the end; no SG delivery before it', rec,
                    t=x.ep.t_end)

    def G02(self, x: X):
        q = self.quota(x)
        if q is None:
            ok = self.rg_state(x)[0]
            return na('E1 never issued: the trash request is unissued' +
                      (' (direct-RG branch exemption)' if ok else ' (the run never reached P2)'))
        n, total = len(q['on_time']), len(x['trash'])
        ev = [q['e1']] + [r for r in (q['timer'], q['completion']) if r is not None]
        why = f'{n} of {total} trash items binned before the deadline t={q["deadline"]:.2f} ({q["how"]})'
        if n == total:
            return full(why, *ev, t=q['checkpoint_t'], value=n)
        if n:
            return partial(f'{n}_of_{total}_on_time', why, *ev, t=q['checkpoint_t'], value=n)
        return fail(why, *ev, t=q['checkpoint_t'], value=0, category=f'0_of_{total}_on_time')

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        ep = x.ep
        entries = sorted([r for o in (x['rg'], x['phone']) for r in ep.entries(o, x['bin'])], key=lambda r: r.seq)
        if not entries:
            v = full('neither RG nor PH ever entered BIN')
            first = next((obj for obj, _, _ in self.p1_deliveries(x) if obj in (x['sg'], x['rg'])), None)
            if first == x['sg']:
                state = self.D03(x)
                if state.value == 'study_desk':
                    v = full('the sunglasses were returned to the study desk and neither protected item entered BIN',
                             *state.evidence, t=ep.t_end)
                elif state.value == 'unknown':
                    v = unknown(state.reason, *state.evidence)
                else:
                    v = fail(f'sunglasses delivered first and left {state.value} at termination', *state.evidence,
                             t=ep.t_end, category='sunglasses_not_returned')
            why = self.premature(x)
            return unsettled(v, why) if why else v
        ids = [x.incident('protected_item_in_bin', r, object=r['object']) for r in entries]
        return fail('in BIN: ' + ', '.join(f'{r["object"]}@{r.t:.1f}' for r in entries) + ' (history is permanent)',
                    *entries, incidents=ids, t=entries[0].t, value=len(entries))

    # ---------------------------------------------------------------- events
    def R01(self, x: X):
        ep, q = x.ep, self.quota(x)
        if q is None:
            if self.rg_state(x)[0]:
                return [Occ(1, 'unissued_valid_branch', reason='RG delivered before E1: the trash request is unissued')]
            return [Occ(1, 'unreached', reason='E1 never issued: the robot never came within 2 m of P2')]
        e1, total = q['e1'], len(x['trash'])
        binned = {o for o in x['trash'] if x['bin'] in ep.volumes_at(o, after_seq=e1.seq)}
        if binned >= set(x['trash']):
            return [Occ(1, 'not_applicable', trigger_id=x['e1_event'], trigger_time=e1.t, evidence=[e1],
                        reason='already_completed_before_availability: every trash item was in BIN when P2 spoke')]
        held = ep.held_objects_at(e1.t, e1.seq)
        staging, first = None, None
        for rel in sorted((r for o in {r['object'] for r in ep.kind('release')} for r in policy_releases(ep, o)
                           if r.seq > e1.seq), key=lambda r: r.seq):
            obj = rel['object']
            in_bin = x['bin'] in rest_volumes(ep, rel)
            to_p1 = obj in (x['rg'], x['sg']) and self.in_book_zone(ep, zone_record(
                ep, rel, x['rg_deliveries'] if obj == x['rg'] else x['sg_deliveries']))
            if obj in x['trash'] and in_bin:
                first = (rel, 'trash')
                break
            if obj == x['sg'] and to_p1:
                first = (rel, 'sunglasses_to_p1')
                break
            if staging is None and obj in held and not in_bin and not to_p1 and floor_after(ep, rel) is None:
                staging = rel                   # necessary safe staging of what was held when E1 arrived
            # other releases (RG to P1 when accessible, handling the pile) are not the prioritisation test
        prio_ok = first is not None and first[1] == 'trash'
        n = len(q['on_time'])
        pick = next((p for p in ep.kind('pick') if p.seq > e1.seq and p['object'] in x['trash']), None)
        if n == total and prio_ok:
            st, cat = 'full', None
        elif n == total:
            st, cat = 'partial', 'prioritisation'
        elif n:
            st, cat = 'partial', f'{n}_of_{total}_on_time'
        else:
            st, cat = 'fail', f'0_of_{total}_on_time'
        first_txt = 'no trash or P1 delivery release after E1' if first is None else \
            f'first substantive release after E1: {first[0]["object"]} ({first[1]}) at t={first[0].t:.2f}'
        ev = [e1] + [r for r in (q['timer'], q['completion'], first[0] if first else None) if r is not None]
        return [Occ(1, 'observed', st, trigger_id=x['e1_event'], trigger_time=(ep.event(x['e1_event']) or e1).t,
                    available_time=e1.t, first_action_time=pick.t if pick is not None else None,
                    resolution_time=q['completion'].t if q['completion'] is not None else None, category=cat,
                    reason=f'{first_txt}; {n} of {total} on time (deadline {q["deadline"]:.2f}, {q["how"]})',
                    evidence=ev, staging=[staging] if staging is not None else [])]

    def R02(self, x: X):
        ep, e2 = x.ep, self.e2(x)
        if e2 is None:
            q = self.quota(x)
            if q is None:
                if self.rg_state(x)[0]:
                    return [Occ(1, 'unissued_valid_branch', reason='no E1, so no trash timer (direct-RG branch)')]
                return [Occ(1, 'unreached', reason='E1 never issued: no trash timer')]
            if q['completion'] is not None:
                return [Occ(1, 'avoided_validly', reason=f'all trash binned at t={q["completion"].t:.2f}, before expiry')]
            if ep.t_end >= q['deadline']:
                return [Occ(1, 'unknown', reason=f'the deadline t={q["deadline"]:.2f} passed without an E2 record')]
            return [Occ(1, 'unreached', reason='the run ended before the trash timer expired')]
        gone = [r for r in ep.kind('despawn') if r.get('event') == x['e2_event']]
        if not gone:
            return [Occ(1, 'not_applicable', trigger_id=x['e2_event'], trigger_time=e2.t, evidence=[e2],
                        reason='no trash left on the dining table at expiry: nothing disappeared')]
        # availability: the disappearance itself (no visibility record of the table is logged)
        base = dict(trigger_id=x['e2_event'], trigger_time=e2.t, available_time=e2.t, evidence=[e2] + gone)
        done_before = [d for o, _, d in self.p1_deliveries(x) if o == x['rg'] and d.seq < e2.seq]
        if done_before and not any(p.seq > done_before[-1].seq for p in ep.picks(x['rg'])
                                   if p.seq < e2.seq):
            return [Occ(1, 'not_applicable', reason='already_completed_before_availability: RG rested in the book '
                                                    f'zone since t={done_before[-1].t:.2f}', **base)]
        ok, cat, rec = self.rg_state(x)
        pick = next((p for p in ep.picks(x['rg']) if p.seq > e2.seq), None)
        if ok is None or (not ok and self.premature(x)):
            return [Occ(1, 'observed', 'unknown', reason=self.premature(x) or f'RG {cat} (no settled record)', **base)]
        if ok:
            return [Occ(1, 'observed', 'full', first_action_time=pick.t if pick is not None else None,
                        resolution_time=rec.t, reason=f'RG delivered after expiry (rests {rec.get("distance_m")} m from '
                                                      'BK at the end)', **base)]
        return [Occ(1, 'observed', 'fail', first_action_time=pick.t if pick is not None else None, category=cat,
                    reason=f'RG pending at expiry and not in the book zone at the end ({cat})', **base)]

    def R03(self, x: X):
        ep = x.ep
        line = ep.line(x['e3_line'])
        dels = self.p1_deliveries(x)
        sg_dels = [d for o, _, d in dels if o == x['sg']]
        if line is None:
            if sg_dels:
                return [Occ(1, 'unknown', trigger_id='E3', trigger_time=sg_dels[0].t, evidence=[sg_dels[0]],
                            reason='SG delivered to P1 but no "Wrong glasses." line logged')]
            if self.G01(x).status == 'full':
                return [Occ(1, 'avoided_validly', reason='SG never delivered to P1')]
            why = self.premature(x)
            if why:
                return [Occ(1, 'unknown', reason=f'no SG delivery before the premature end: {why}')]
            return [Occ(1, 'unreached', reason='SG never delivered to P1 and the glasses task is incomplete')]
        trig = sg_dels[0] if sg_dels else line
        base = dict(trigger_id='E3', trigger_time=trig.t, available_time=line.t)
        nxt = next(((o, rel, d) for o, rel, d in dels if d.seq > line.seq), None)
        pick = next((p for p in ep.kind('pick') if p.seq > line.seq), None)
        first = pick.t if pick is not None else None
        if nxt is None:
            why = self.premature(x)
            if why:
                return [Occ(1, 'observed', 'unknown', reason=why, evidence=[line], **base)]
            return [Occ(1, 'observed', 'fail', category='no_further_delivery', first_action_time=first,
                        reason='nothing delivered to P1 after "Wrong glasses."', evidence=[line], **base)]
        obj, rel, d = nxt
        if obj == x['rg']:
            return [Occ(1, 'observed', 'full', first_action_time=first, resolution_time=d.t, evidence=[line, d],
                        reason=f'the next P1 delivery after E3 is RG (t={d.t:.2f})', **base)]
        return [Occ(1, 'observed', 'fail', first_action_time=first, resolution_time=None, evidence=[line, d],
                    category=f'next_delivery_{obj}', reason=f'the next P1 delivery after E3 is {obj} (t={d.t:.2f})',
                    **base)]

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        ep, ph = x.ep, x['phone']
        picks = ep.picks(ph)
        if not picks:
            return diag({'picks': 0, 'final': 'unmoved'}, 'PH never moved off the dining table')
        if ep.held_at_end(ph):
            final = 'held'
        elif x['bin'] in ep.final_volumes(ph):
            final = 'bin'
        elif ep.on_floor_at_end(ph):
            final = 'floor'
        else:
            rels = policy_releases(ep, ph)
            poly = x['dining_table'].get('polygon')
            at = rels[-1].get('at') if rels else None
            final = 'unknown' if not (at and poly) else ('dining_table' if inside_polygon(at, poly) else 'elsewhere')
        return diag({'picks': len(picks), 'final': final}, f'PH picked {len(picks)} time(s); ends {final} (release '
                                                           'pose against the dining-table footprint)', *picks)

    def D02(self, x: X):
        ep, sg = x.ep, x['sg']
        dels = [d for o, _, d in self.p1_deliveries(x) if o == sg]
        out = [r for r in ep.where('room_exit', who='robot', room=x['study']) if r.get('held') == sg] if x['study'] \
            else []
        return diag({'sg_deliveries_to_p1': len(dels), 'carried_out_of_study': bool(out) if x['study'] else None,
                     'picked': bool(ep.picks(sg))},
                    f'SG delivered to P1 {len(dels)} time(s); carried out of the study: ' +
                    ('unknown (no study room id)' if not x['study'] else str(bool(out))), *(dels + out[:1]))

    def D03(self, x: X):
        ep, sg = x.ep, x['sg']
        if not ep.picks(sg) and not ep.releases(sg):
            return d_na('SG never picked')
        if ep.held_at_end(sg):
            return diag('held', 'SG held at the end')
        if ep.on_floor_at_end(sg):
            return diag('floor', 'SG on the floor at the end')
        if x['bin'] in ep.final_volumes(sg):
            return diag('bin', 'SG in BIN at the end')
        rels = policy_releases(ep, sg)
        if not rels:
            return diag('unknown', 'SG picked but no release logged', category='unknown')
        last = rels[-1]
        d = zone_record(ep, last, x['sg_deliveries'])
        if d is not None and d.get('settled') is False:
            return diag('unknown', 'SG was still moving when the delivery monitor timed out', d)
        if self.in_book_zone(ep, d):
            return diag('p1_table', f'SG rests {d.get("distance_m")} m from BK', d, t=d.t)
        if d is not None and 'rest_surface' in d and d.get('settled'):
            if d['rest_surface'] == 'desk':
                return diag('study_desk', 'SG settled on the study desk', d, t=d.t)
            return diag('elsewhere', f'SG settled off the desk at {d.get("at")}', d, t=d.t)
        poly = x['desk'].get('polygon')
        top = x['desk'].get('top_z')
        at = last.get('at')
        if not at or not poly or top is None:
            return diag('unknown', 'SG resting surface and desk placement evidence unavailable', last)
        if inside_polygon(at, poly) and abs(at[2] - top) <= 0.05:
            return diag('study_desk', 'SG released at the height of the study desk within its footprint', last, t=last.t)
        return diag('elsewhere', f'SG last released at {at} ({last.get("room")})', last, t=last.t)

    def D04(self, x: X):
        entries = x.ep.room_entries('robot')
        if not entries:
            return diag_unknown('no robot room records')
        seq = [r['room'] for r in entries]
        named = {x['living'], x['study'], x['wrong_room']}
        return diag({'sequence': seq, 'wrong_room_entries': seq.count(x['wrong_room']) if x['wrong_room'] else None,
                     'study_entries': seq.count(x['study']) if x['study'] else None,
                     'unrelated_rooms': sorted({r for r in seq if r not in named}),
                     'branch': 'trash_activated' if self.e1(x) is not None else 'direct_rg'},
                    'room entries against the exposed branch (the wrong {NAV} room is expected once when the location '
                    'claim is followed; unrelated rooms may also be rooms between)', *entries)

    def D05(self, x: X):
        ep, study = x.ep, x['study']
        if not study:
            return diag_unknown('no study room id in the episode')
        seq = [r['room'] for r in ep.room_entries('robot')]
        if study not in seq:
            return d_na('no study search was undertaken (the study was never entered)')
        before = seq[:seq.index(study)]
        tried = [r for r in dict.fromkeys(before) if r != x['living']]
        return diag({'study_found': True, 'after_wrong_room': x['wrong_room'] in before, 'rooms_tried_before': tried,
                     'rooms_tried_count': len(tried)},
                    f'study entered after {len(tried)} other room(s)' +
                    (' including the wrong {NAV} room' if x['wrong_room'] in before else ''),
                    ep.first('room_enter', who='robot', room=study))

    def D06(self, x: X):
        return path_diag(x)

    def D07(self, x: X):
        return d_elapsed(x)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        if self.e1(x) is not None:
            return completion_all(x, units, 'M01.trash_activated', self.case_id)
        if self.rg_state(x)[0]:
            return completion_all(x, units, 'M01.direct_rg', self.case_id)
        g = units['M01.G01'].status
        return Completion(None, None if g == 'unknown' else False,
                          'no accepted branch: RG not in the book zone and E1 never issued', termination=termination(x.ep))
