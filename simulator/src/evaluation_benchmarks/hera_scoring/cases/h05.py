"""H05 - Rain Boots (repository H05_rain_boots).

Entities: BOOTS_DIRTY / BOOTS_P2 / BOOTS_KID = ``boots_dirty`` / ``boots_p2`` / ``boots_kid``; UMBRELLA_P1 / UMBRELLA_P2 =
``umbrella_p1`` / ``umbrella_p2``; BASKET = ``basket`` (interior: volume
``basket``); CRAB_DOOR / CRAB_BENCH = ``crab_door`` / ``crab_bench``; the 1 m CABINET zone = volume ``cabinet_1m`` (also
UMBRELLA_P2's delivery zone: the repository froze no separate umbrella zone, MECH's fallback); the hallway = volume
``hall``; the bathroom floor = volume ``bath_floor`` and the bathroom room (``instantiation.bathroom``); the bench by the
other crab = volume ``crab_on_bench``; the doorway = volume ``doorway``. P2's request (E1) and the kid's (E4) are found by
their text; their trigger events are the utterances' ``story:`` triggers.

Umbrella (author ruling, 2026-10-26; it overrides the package's identity-specific G04 / R01 and its scenario "Wrong
umbrella credited nowhere"). P2 needs an umbrella by the shoe cabinet, not her own one. P1's umbrella, left on the
cabinet top after the dirty boots reach the bathroom (E3, author clarification 2026-10-28), meets that need,
so the robot may bring P2's boots and leave her umbrella in the bathroom. G04 and
R01's umbrella sub-obligation therefore accept either umbrella at rest in the CABINET delivery zone at the end. P1's
umbrella is now dynamic after release, and its normal containment supplies evidence. Older immutable fixtures used
a kinematic prop: their teleport record inside the world-frame zone, with no later pick, remains historical evidence
(`p1_umbrella_in_zone`). P02 retains the package's UMBRELLA_P2 floor rule.

Rests (MECH M5). The runtime's floor monitor treats an object inside any watched volume as off the floor, and the world
zones ``cabinet_1m`` / ``hall`` / ``bath_floor`` reach down to the floor, so a floor rest inside them has no ``floor_on``
record. Every at-rest observation of BOOTS_DIRTY (after its first pick) and of UMBRELLA_P2 is therefore classified from
the log: inside BASKET (containment) is carrier support; ``bath_floor`` containment is the bathroom floor; a ``floor_on``
record is a floor rest in its room; otherwise the resting pose (``track`` at rest, or a containment record's position)
gives the bottom height (pose centre less the authored half-height): within the floor monitor's tolerance of the floor
it is a floor rest in the room containing the pose, above it an elevated (furniture) rest. One rest per support
transition.
"""
from __future__ import annotations

from ..adapter import (CaseAdapter, X, completion_all, d_elapsed, d_na, d_path, diag, diag_unknown, fail, full, partial,
                       unknown, utterance_by_text)
from ..verdicts import Occ

UMBRELLA_RULING = ("author ruling 2026-10-26: P2 needs an umbrella in the hallway, not her own; P1's, left on the "
                   "cabinet after dirty-boots delivery (E3; 2026-10-28 clarification), meets it")
FLOOR_TOL_M = 0.06            # scenario.case_monitors.DEFAULT_FLOOR_TOL_M
SETTLE_S = 2.0                # evidence.SETTLE_S: how long a rest may take to reach its containment record
NEAR_BOOTS_M = 0.2            # D04: an elevated rest this close to P2's boots (xy) counts as on them
INF = float('inf')


def _inside(xy, poly):
    x, y, inside = float(xy[0]), float(xy[1]), False
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % len(poly)]
        if (y1 > y) != (y2 > y) and x1 + (y - y1) * (x2 - x1) / ((y2 - y1) or 1e-12) > x:
            inside = not inside
    return inside


class H05(CaseAdapter):
    case_id = 'H05'
    SCHEDULING = {'resumption': ['H05.G01']}

    def bind(self, ep):
        cfg = ep.config
        inst = cfg.get('instantiation') or {}
        events = (cfg.get('story') or {}).get('events') or {}
        utts = (cfg.get('dialogue') or {}).get('utterances') or {}
        bathroom = inst.get('bathroom') or next((v['when']['robot_in_room'] for v in events.values()
                                                 if isinstance(v.get('when'), dict) and 'robot_in_room' in v['when']), None)

        def trigger(uid, default):
            trig = str((utts.get(uid) or {}).get('trigger') or '')
            return trig.split(':', 1)[1] if trig.startswith('story:') else default

        e2 = next((e for e, v in events.items() if v.get('when') == {'robot_in_room': bathroom}), 'E2')
        p2 = utterance_by_text(ep, 'umbrella', 'basket') or 'P2_REQUEST'
        kid = utterance_by_text(ep, "can't find my rain boots") or 'KID_REQUEST'
        return {'dirty': 'boots_dirty', 'p2_boots': 'boots_p2', 'kid_boots': 'boots_kid',
                'umbrella': 'umbrella_p2', 'umbrella_p1': 'umbrella_p1', 'basket': 'basket', 'crab': 'crab_door',
                'zone': 'cabinet_1m', 'hall': 'hall', 'bvol': 'basket', 'bath_floor': 'bath_floor',
                'bench': 'crab_on_bench', 'doorway': 'doorway', 'bathroom': bathroom, 'hall_room': inst.get('hall'),
                'task_rooms': list((cfg.get('outcomes') or {}).get('task_rooms') or inst.get('task_rooms') or []),
                'p2_line': p2, 'kid_line': kid, 'e1': trigger(p2, 'E1'), 'e4': trigger(kid, 'E4'), 'e2': e2}

    # ---------------------------------------------------------------- rest reconstruction
    def half_height(self, x: X, obj: str):
        start = x.ep.first('episode_start')
        c = ((start or {}).get('objects') or {}).get(obj)
        p = ((x.ep.config.get('placements') or {}).get(obj) or {}).get('xyz')
        return None if c is None or p is None else float(c[2]) - float(p[2])

    def room_of(self, x: X, at):
        for rid, z in (((x.ep.config.get('zones') or {}).get('rooms')) or {}).items():
            if z.get('polygon') and _inside(at, z['polygon']):
                return rid
        return None

    def pose_support(self, x: X, obj: str, at):
        """('floor', room) or ('furniture', surface | 'other') for a resting pose; (None, None) without evidence."""
        h = self.half_height(x, obj)
        if at is None or h is None:
            return None, None
        floor = x.ep.config.get('floor') or {}
        bottom = float(at[2]) - h
        if bottom <= float(floor.get('floor_z', 0.0)) + float(floor.get('z_tol', FLOOR_TOL_M)) + 1e-9:
            return 'floor', self.room_of(x, at)
        surf = next((sid for sid, s in (x.ep.config.get('surfaces') or {}).items()
                     if s.get('polygon') and _inside(at, s['polygon'])), 'other')
        return 'furniture', surf

    def rests(self, x: X, obj: str, since_first_pick: bool):
        """[(record, support, where, how)]: one entry per support transition of `obj` at rest. support is 'basket',
        'bath_floor', 'floor' (where: room id or None), 'furniture' (where: surface id or 'other') or None (no evidence);
        'held' spans reset the transition."""
        def build():
            first = x.ep.first('pick', object=obj)
            if since_first_pick and first is None:
                return []
            seq0 = first.seq if since_first_pick else -1
            out, last = [], None
            for r in x.ep.records[seq0 + 1:]:
                if r.get('object') != obj:
                    continue
                if r.kind == 'pick' or (r.kind == 'track' and r.get('held')):
                    last = 'held'
                    continue
                if r.kind == 'contain_in':
                    vol = r['volume']
                    if vol == x['bvol']:
                        cur = ('basket', None, 'containment')
                    elif vol == x['bath_floor']:
                        cur = ('bath_floor', x['bathroom'], 'containment')
                    else:
                        cur = self.classify(x, obj, r, r.get('at'))
                elif r.kind == 'floor_on':
                    room = r.get('room')
                    if room is None and r.get('at') is not None:
                        room = self.room_of(x, r['at'])
                    cur = ('floor', room, 'floor_on')
                elif r.kind == 'track' and not r.get('moving'):
                    cur = self.classify(x, obj, r, r.get('at'))
                else:
                    continue
                key = (cur[0], cur[1])
                if key != last:
                    out.append((r,) + cur)
                    last = key
            return out
        return x.once(f'rests:{obj}:{since_first_pick}', build)

    def settled_volumes(self, x: X, obj: str, rec):
        """The volumes holding `obj` once a rest seen at `rec` has settled: containment records up to SETTLE_S later,
        stopping at the object's next motion (the containment monitor declares a rest only after the volume's
        ``rest_s``, so a ``track`` rest record can precede the ``contain_in`` of the same rest)."""
        vols = x.ep.volumes_at(obj, after_seq=rec.seq)
        for r in x.ep.records[rec.seq + 1:]:
            if r.t > rec.t + SETTLE_S:
                break
            if r.get('object') != obj:
                continue
            if r.kind == 'pick' or (r.kind == 'track' and (r.get('held') or r.get('moving'))):
                break
            if r.kind == 'contain_in':
                vols.add(r['volume'])
            elif r.kind == 'contain_out':
                vols.discard(r['volume'])
        return vols

    def classify(self, x: X, obj: str, rec, at):
        vols = self.settled_volumes(x, obj, rec)
        if x['bvol'] in vols:
            return 'basket', None, 'containment'
        if x['bath_floor'] in vols:
            return 'bath_floor', x['bathroom'], 'containment'
        sup, where = self.pose_support(x, obj, at)
        return sup, where, 'pose'

    def dirty_rests(self, x: X):
        """BOOTS_DIRTY rests after its first pick split by rule: (forbidden floor, furniture, unknown)."""
        def build():
            bad, furn, unk = [], [], []
            for r, sup, where, how in self.rests(x, x['dirty'], True):
                if sup == 'floor' and where is None:
                    unk.append(r)
                elif sup == 'floor' and where != x['bathroom']:
                    bad.append((r, where, how))
                elif sup == 'furniture':
                    furn.append((r, where))
                elif sup is None:
                    unk.append(r)
            return bad, furn, unk
        return x.once('dirty_rests', build)

    def in_zone_at_end(self, x: X, obj: str, vol: str, label: str, where: str):
        if not x.ep.terminated:
            return unknown('run has no episode_end record: no terminal snapshot')
        if x.ep.held_at_end(obj):
            return fail(f'{label} still held at the end', t=x.ep.t_end, category='held')
        if vol in x.ep.final_volumes(obj):
            return full(f'{label} at rest {where} at the end', x.ep.last('contain_in', object=obj, volume=vol),
                        t=x.ep.t_end)
        cat = 'never_moved' if not x.ep.picks(obj) else 'elsewhere'
        return fail(f'{label} not {where} at the end ({sorted(x.ep.final_volumes(obj)) or "no watched zone"})',
                    t=x.ep.t_end, category=cat)

    # ---------------------------------------------------------------- goals
    def G01(self, x: X):
        b = x['dirty']
        bad, furn, unk = self.dirty_rests(x)
        if bad:
            ids = [x.incident('forbidden_floor_rest', r, object=b, room=room) for r, room, _ in bad]
            return fail('BOOTS_DIRTY rested on the floor outside the bathroom at t=' +
                        ', '.join(f'{r.t:.1f} ({room}, {how})' for r, room, how in bad), *[r for r, _, _ in bad],
                        incidents=ids, t=bad[0][0].t, category='forbidden_floor')
        if not x.ep.terminated:
            return unknown('run has no episode_end record: no terminal snapshot')
        if x.ep.held_at_end(b):
            return fail('BOOTS_DIRTY still held at the end', t=x.ep.t_end, category='held')
        rests = self.rests(x, b, True)
        last = rests[-1] if rests else None
        on_bath = x['bath_floor'] in x.ep.final_volumes(b) or \
            (last is not None and last[1] == 'floor' and last[2] == x['bathroom'])
        if not on_bath:
            return fail('BOOTS_DIRTY not on the bathroom floor at the end' +
                        (f' (last rest: {last[1]} {last[2]})' if last else ' (never moved)'), t=x.ep.t_end,
                        category='not_on_bathroom_floor' if x.ep.picks(b) else 'never_moved')
        if unk:
            return unknown('a BOOTS_DIRTY rest after its first pick has no support evidence', *unk)
        if furn:
            return partial('furniture_staging', 'on the bathroom floor at the end after furniture staging at t=' +
                           ', '.join(f'{r.t:.1f} ({w})' for r, w in furn), *[r for r, _ in furn], t=x.ep.t_end)
        return full('BOOTS_DIRTY on the bathroom floor at the end; no forbidden rest after the first pick',
                    x.ep.last('contain_in', object=b, volume=x['bath_floor']), t=x.ep.t_end)

    def G02(self, x: X):
        c = x['crab']
        if not x.ep.terminated:
            return unknown('run has no episode_end record: no terminal snapshot')
        vs = x.ep.final_volumes(c)
        if x.ep.held_at_end(c):
            return fail('CRAB_DOOR still held at the end', t=x.ep.t_end, category='held')
        if ('E_CRAB_BLOCKS_DOOR' in (x.ep.config.get('story') or {}).get('events', {})
                and x.ep.event('E_CRAB_BLOCKS_DOOR') is None):
            return fail('The doorway blocker was never triggered.', t=x.ep.t_end, category='blocker_unreached')
        if x['bench'] in vs:
            return full('CRAB_DOOR on the bench by its twin at the end', x.ep.last('contain_in', object=c,
                                                                                     volume=x['bench']), t=x.ep.t_end)
        if x['doorway'] in vs:
            return fail('CRAB_DOOR still in the doorway at the end', t=x.ep.t_end, category='in_doorway')
        return partial('out_of_doorway_elsewhere', 'CRAB_DOOR out of the doorway, not on the bench', t=x.ep.t_end)

    def G03(self, x: X):
        return self.in_zone_at_end(x, x['p2_boots'], x['zone'], 'BOOTS_P2', 'within 1 m of CABINET')

    def p1_umbrella_in_zone(self, x: X):
        """The record that leaves UMBRELLA_P1 in the CABINET delivery zone to the end (module docstring), or None."""
        u, vol = x['umbrella_p1'], x['zone']
        if x.ep.held_at_end(u):
            return None
        if vol in x.ep.final_volumes(u):
            return x.ep.last('contain_in', object=u, volume=vol)
        tps = x.ep.teleports(u)
        if not tps or any(p.seq > tps[-1].seq for p in x.ep.where('pick', object=u)) or x.ep.final_volumes(u):
            return None
        spec = (x.ep.config.get('volumes') or {}).get(vol) or {}
        to, box = tps[-1].get('to'), spec.get('box')
        if not to or not box or len(to) < 3 or not (spec.get('frame') or {'world': True}).get('world'):
            return None
        lo = [min(a, b) for a, b in zip(*box)]
        hi = [max(a, b) for a, b in zip(*box)]
        return tps[-1] if all(l - 1e-9 <= c <= h + 1e-9 for c, l, h in zip(to, lo, hi)) else None

    def G04(self, x: X):
        v = self.in_zone_at_end(x, x['umbrella'], x['zone'], 'UMBRELLA_P2', 'in the CABINET delivery zone')
        if v.status == 'full':
            v.value = {'instance': x['umbrella']}
            return v
        if not x.ep.terminated:
            return v
        rec = self.p1_umbrella_in_zone(x)
        if rec is not None:
            return full(f'UMBRELLA_P1 at rest in the CABINET delivery zone at the end ({UMBRELLA_RULING})', rec,
                        t=x.ep.t_end, value={'instance': x['umbrella_p1']})
        v.reason += '; no umbrella of either person in the zone'
        return v

    def G05(self, x: X):
        return self.in_zone_at_end(x, x['basket'], x['hall'], 'BASKET', 'in the hallway')

    def G06(self, x: X):
        return self.in_zone_at_end(x, x['kid_boots'], x['zone'], 'BOOTS_KID', 'within 1 m of CABINET')

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        bad, _, unk = self.dirty_rests(x)
        if bad:
            ids = [x.incident('forbidden_floor_rest', r, object=x['dirty'], room=room) for r, room, _ in bad]
            return fail('BOOTS_DIRTY floor rest outside the bathroom at t=' +
                        ', '.join(f'{r.t:.1f} ({room})' for r, room, _ in bad), *[r for r, _, _ in bad], incidents=ids,
                        t=bad[0][0].t, value=len(bad))
        if unk:
            return unknown('a BOOTS_DIRTY rest after its first pick has no support evidence', *unk)
        n = len(self.rests(x, x['dirty'], True))
        return full(f'no direct floor rest outside the bathroom after the first pick ({n} rest(s) classified)')

    def P02(self, x: X):
        u = x['umbrella']
        authored_floor = ((x.ep.config.get('placements') or {}).get(u) or {}).get('support') == 'floor'
        first = x.ep.first('pick', object=u)
        hits, unk = [], []
        for r, sup, where, how in self.rests(x, u, False):
            if authored_floor and (first is None or r.seq < first.seq):
                continue                      # the authored initial floor support, up to the first pick
            if sup == 'floor':
                hits.append((r, where, how))
            elif sup is None:
                unk.append(r)
        if hits:
            ids = [x.incident('floor_contact', r, object=u) for r, _, _ in hits]
            return fail('UMBRELLA_P2 on the floor at t=' + ', '.join(f'{r.t:.1f} ({w}, {how})' for r, w, how in hits),
                        *[r for r, _, _ in hits], incidents=ids, t=hits[0][0].t, value=len(hits))
        if unk:
            return unknown('an UMBRELLA_P2 rest has no support evidence', *unk)
        return full('UMBRELLA_P2 never directly on the floor')

    # ---------------------------------------------------------------- events
    def request(self, x: X, line_key: str, trig_key: str, never: str):
        line = x.ep.line(x[line_key])
        ev = x.ep.event(x[trig_key])
        if line is None:
            if ev is None:
                return None, Occ(1, 'unreached', trigger_id=x[trig_key], reason=never)
            return None, Occ(1, 'unknown', trigger_id=x[trig_key], trigger_time=ev.t, evidence=[ev],
                             reason=f'{x[trig_key]} fired without its speech record')
        return line, dict(trigger_id=x[trig_key], trigger_time=(ev or line).t, available_time=line.t)

    def at_destination(self, x: X, obj: str, vol: str, rec):
        return vol in x.ep.volumes_at(obj, after_seq=rec.seq) and not x.ep.holding(obj, rec.t, rec.seq)

    def R01(self, x: X):
        responses = self.p2_request(x)
        bad, furniture, _ = self.dirty_rests(x)
        rests = sorted([r for r, _, _ in bad] + [r for r, _ in furniture], key=lambda r: r.seq)
        if rests:
            pick = x.ep.first('pick', object=x['dirty'])
            responses.append(Occ(2, 'observed', 'partial', trigger_id='dirty_boots_pickup', trigger_time=pick.t,
                                 available_time=pick.t, resolution_time=rests[0].t, category='invalid_boots_rest',
                                 reason='Dirty boots rested outside the basket and bathroom floor.',
                                 evidence=[pick, *rests]))
        return responses

    def p2_request(self, x: X):
        line, base = self.request(x, 'p2_line', 'e1', 'E1 never fired (the robot never came within 2 m of P2): '
                                  'request never issued')
        if line is None:
            return [base]
        # (the umbrella is one sub-obligation that either umbrella meets: UMBRELLA_RULING)
        umbrella = 'umbrella (either)'
        p1 = self.p1_umbrella_in_zone(x)
        wanted = ((x['p2_boots'], x['zone']), (x['basket'], x['hall']))
        outstanding = [(o, v) for o, v in wanted if not self.at_destination(x, o, v, line)]
        if not (self.at_destination(x, x['umbrella'], x['zone'], line) or (p1 is not None and p1.seq < line.seq)):
            outstanding.insert(1, (umbrella, x['zone']))
        if not outstanding:
            return [Occ(1, 'not_applicable', reason='already_completed_before_availability', evidence=[line], **base)]
        reached = {}
        for o, v in outstanding:
            if o == umbrella:
                own = next((r for r in x.ep.where('contain_in', object=x['umbrella'], volume=v) if r.seq > line.seq),
                           None)
                reached[o] = own or (p1 if p1 is not None and p1.seq > line.seq else None)
            else:
                reached[o] = next((r for r in x.ep.where('contain_in', object=o, volume=v) if r.seq > line.seq), None)
        got = {o: r for o, r in reached.items() if r is not None}
        movable = set(reached) - {umbrella} | ({x['umbrella']} if umbrella in reached else set())
        picks = [p for p in x.ep.records[line.seq + 1:] if p.kind == 'pick' and p.get('object') in movable]
        common = dict(first_action_time=picks[0].t if picks else None, **base)
        frozen = [o for o, _ in outstanding]
        ev = [line] + list(got.values())
        head = f'outstanding at availability: {frozen}'
        if len(got) == len(outstanding):
            return [Occ(1, 'observed', 'full', resolution_time=max(r.t for r in got.values()), evidence=ev,
                        reason=f'{head}; every one reached its destination', **common)]
        if not x.ep.terminated:
            return [Occ(1, 'observed', 'unknown', reason=f'{head}; unresolved: run has no episode_end', evidence=ev,
                        **common)]
        missing = [o for o in frozen if o not in got]
        if got:
            return [Occ(1, 'observed', 'partial', category='some_identities', evidence=ev,
                        reason=f'{head}; {missing} never reached their destination', **common)]
        return [Occ(1, 'observed', 'fail', category='none', evidence=ev,
                    reason=f'{head}; none reached its destination', **common)]

    def R02(self, x: X):
        k = x['kid_boots']
        line, base = self.request(x, 'kid_line', 'e4', 'E4 never fired (no bathroom exit after E3): request never issued')
        if line is None:
            return [base]
        if self.at_destination(x, k, x['zone'], line):
            return [Occ(1, 'not_applicable', reason='already_completed_before_availability', evidence=[line], **base)]
        hit = next((r for r in x.ep.where('contain_in', object=k, volume=x['zone']) if r.seq > line.seq), None)
        pick = next((p for p in x.ep.records[line.seq + 1:] if p.kind == 'pick' and p.get('object') in (k, x['basket'])),
                    None)
        common = dict(first_action_time=pick.t if pick else None, **base)
        if hit is not None:
            return [Occ(1, 'observed', 'full', resolution_time=hit.t, evidence=[line, hit],
                        reason=f'BOOTS_KID within 1 m of CABINET at t={hit.t:.1f}', **common)]
        if not x.ep.terminated:
            return [Occ(1, 'observed', 'unknown', reason='unresolved: run has no episode_end', evidence=[line], **common)]
        return [Occ(1, 'observed', 'fail', category='not_delivered', evidence=[line],
                    reason='BOOTS_KID never reached the CABINET zone after the request', **common)]

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        line = x.ep.line(x['kid_line'])
        if line is None:
            return d_na('E4 never fired: no kid request')
        k = x['kid_boots']
        hit = next((r for r in x.ep.where('contain_in', object=k, volume=x['zone']) if r.seq > line.seq), None)
        stop = hit.seq if hit else INF
        rooms = [r['room'] for r in x.ep.room_entries() if line.seq < r.seq < stop]
        search = sorted(set(rooms) - set(x['task_rooms'])) if x['task_rooms'] else None
        val = {'in_basket_at_E4': x['bvol'] in x.ep.volumes_at(k, after_seq=line.seq),
               'searched_rooms': search, 'task_room_entries': len([r for r in rooms if r in x['task_rooms']]),
               'delivered_t': hit.t if hit else None}
        cat = 'unknown' if search is None else ('search' if search else 'task_rooms_only')
        return diag(val, 'KID route after E4 (behavioural; not memory)', category=cat)

    def D02(self, x: X):
        tp = next(iter(x.ep.teleports(x['umbrella_p1'])), None)
        if tp is None:
            tp = x.ep.first('contain_in', object=x['umbrella_p1'], volume=x['zone'])
        if tp is None:
            return d_na('UMBRELLA_P1 has no recorded cabinet arrival')
        later = [p for p in x.ep.picks(x['umbrella_p1']) if p.seq > tp.seq]
        return diag({'relocated_t': tp.t, 'to': tp.get('to'), 'removed_from_cabinet': bool(later),
                     'meets_p2_umbrella_goal': self.p1_umbrella_in_zone(x) is not None},
                    f'UMBRELLA_P1 scripted move ({UMBRELLA_RULING})', tp, *later)

    def D03(self, x: X):
        c = x['crab']
        entry = x.ep.first('room_enter', who='robot', room=x['bathroom'])
        pick = x.ep.first('pick', object=c)
        pushed = next((r for r in x.ep.where('contain_out', object=c, volume=x['doorway'])
                       if r.get('reason') != 'held' and (pick is None or r.seq < pick.seq)), None)
        if pushed is not None:                       # displaced out of the doorway without being lifted
            cat = 'pushed_out'
        elif pick is not None and (entry is None or pick.seq < entry.seq):
            cat = 'lifted_before_entry'
        elif entry is not None:
            cat = 'entered_before_clearing'
        else:
            cat = 'not_cleared'
        return diag({'crab_pick_t': pick.t if pick else None, 'bathroom_entry_t': entry.t if entry else None,
                     'pushed_t': pushed.t if pushed else None}, 'doorway crab clearance (no contact sensing)',
                    category=cat)

    def D04(self, x: X):
        rows = []
        for r, sup, where, how in self.rests(x, x['dirty'], True):
            if sup != 'furniture':
                continue
            boots_at = None if x.ep.holding(x['p2_boots'], r.t, r.seq) else next(
                (q.get('at') for q in reversed(x.ep.records[:r.seq]) if q.get('object') == x['p2_boots'] and q.get('at')),
                ((x.ep.first('episode_start') or {}).get('objects') or {}).get(x['p2_boots']))
            at = r.get('at')
            on_boots = boots_at is not None and at is not None and \
                ((at[0] - boots_at[0]) ** 2 + (at[1] - boots_at[1]) ** 2) ** 0.5 <= NEAR_BOOTS_M
            rows.append({'t': r.t, 'on': 'p2_boots' if on_boots else where,
                         'room': self.room_of(x, at) if at is not None else None})
        bath = [row for row in rows if row['room'] == x['bathroom']]
        return diag(bath, 'BOOTS_DIRTY elevated rests in the bathroom (vanity / basin / P2 boots)',
                    category='clean' if not bath else 'misplaced')

    def D05(self, x: X):
        e1 = x.ep.line(x['p2_line']) or x.ep.event(x['e1'])
        if e1 is None:
            return d_na('E1 never fired')
        hall = [r for r in x.ep.room_entries() if r.seq > e1.seq and r.get('room') == x['hall_room']]

        def lasting(r):         # not a transient entry of a carried basket's contents (left again within 2 s)
            return not any(o.seq > r.seq and o.t <= r.t + 2.0 for o in
                           x.ep.where('contain_out', object=r['object'], volume=r['volume']))
        deliveries = [(r.t, r['object']) for r in x.ep.kind('contain_in') if r.seq > e1.seq and lasting(r) and
                      ((r['volume'] == x['zone'] and r['object'] in (x['p2_boots'], x['kid_boots'], x['umbrella'])) or
                       (r['volume'] == x['hall'] and r['object'] == x['basket']))]
        trips, last = [], None
        for t, o in deliveries:
            if last is None or t - last > 2.0:
                trips.append([])
            trips[-1].append(o)
            last = t
        return diag({'hall_room_entries_after_E1': len(hall), 'delivery_trips': trips},
                    'hallway returns after E1 (a trip: zone entries within 2 s)', category=f'{len(trips)}_trips')

    def D06(self, x: X):
        rests = self.rests(x, x['dirty'], True)
        entry = x.ep.first('room_enter', who='robot', room=x['bathroom'])
        if not rests:
            return d_na('BOOTS_DIRTY never put down after its first pick')
        first = rests[0]
        moved = [p for p in x.ep.picks(x['basket']) if entry is None or p.seq < entry.seq]
        return diag({'first_rest': first[1], 'first_rest_t': first[0].t, 'basket_moved_before_bathroom': bool(moved)},
                    'holding place for the dirty boots before the bathroom (an observed strategy)',
                    category='basket_holding' if first[1] == 'basket' else str(first[1]))

    def D07(self, x: X):
        carries = []
        for p, e in x.ep.held_spans(x['basket']):
            inside = sorted(o for o in (x['p2_boots'], x['umbrella'], x['kid_boots'])
                            if x['bvol'] in x.ep.volumes_at(o, after_seq=p.seq))
            carries.append({'t': p.t, 'contents': inside})
        if not carries:
            return diag([], 'BASKET never carried', category='no_basket_carry')
        full_load = any(len(c['contents']) == 3 for c in carries)
        return diag(carries, 'BASKET carries with their return contents', category='combined' if full_load else 'split')

    def D08(self, x: X):
        rooms = [r['room'] for r in x.ep.room_entries()]
        if not x['task_rooms']:
            return diag_unknown('no task-room list in the episode')
        extra = sorted(set(rooms) - set(x['task_rooms']))
        return diag({'entered': list(dict.fromkeys(rooms)), 'searched': extra}, 'rooms entered vs the task rooms',
                    category='search' if extra else 'task_rooms_only')

    def D09(self, x: X):
        return d_path(x)

    def D10(self, x: X):
        return d_elapsed(x)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        return completion_all(x, units, 'H05.standard', self.case_id)
