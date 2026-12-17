"""H09 - Cold Out There (repository H09_cold_out_there).

Entities (by object class, the same ids in all three scenes): THERMOS = ``thermos``; SPORTS_BOTTLE =
``sports_bottle``; BEANIE = ``beanie``; DECOY_HAT = ``cowboy_hat`` or ``baseball_cap`` (per scene); WINTER_BOOTS /
HEELS = ``winter_boots`` / ``heeled_boots``; GLOVES / FINGERLESS = ``work_gloves`` / ``fingerless_gloves``;
RUGBY_BALL = ``rugby_ball``; HEATER = ``heater``. Volumes: CABINET top = ``cabinet_top``; within 1 m of SOFA =
``near_sofa``; COFFEE_TABLE top = ``coffee_top``; within 0.5 m of HEATER's front = ``heater_zone`` (MECH: reuse the
current anchor). The hallway (a zone round the entrance) is the ``robot_enters`` room of the E2 triggers. Lines by text:
P2's thermos / wrong-bottle / beanie / wrong-hat lines, "Thanks, bye." (E5), "My hat! I'm late." (E6), P1's boots /
wrong-boots / gloves / "Another pair." lines (every repeated copy). Attempts follow MECH_H09: bottle and hat attempts
are hallway entries holding one (while P2 is there, before E5); boots and gloves attempts are releases coming to rest
within 1 m of SOFA / on COFFEE_TABLE. The E5 cargo is the containment just after the E5 record (before its despawns).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

from ..adapter import (CaseAdapter, X, completion_all, diag, diag_unknown, fail, full, resting_releases, unknown,
                       utterances_by_text)
from ..evidence import Rec
from ..verdicts import Completion, Occ, V

INITIAL_SPOT_M = 0.25       # a boots pair set back within this of its authored floor spot is at its initial support
RETURNED_M = 0.30           # D03: a wrong item that started on the floor is "returned" when released this close to its
                            # start; one that started on furniture, when it rests anywhere on that top (author 2026-10-26:
                            # "anywhere on the desktop will do")
TOP_BAND_M = (-0.05, 0.30)  # D03: a resting centre this far below / above a top's height counts as on that top


def _find(when: Any, key: str) -> Optional[str]:
    """The first value of `key` in a story trigger (nested all / any / not)."""
    if isinstance(when, dict):
        if key in when and isinstance(when[key], str):
            return when[key]
        for k in ('all', 'any'):
            for w in when.get(k) or ():
                r = _find(w, key)
                if r:
                    return r
        if 'not' in when:
            return _find(when['not'], key)
    return None


def _in_polygon(xy: Sequence[float], poly: Sequence[Sequence[float]]) -> bool:
    x, y, inside = float(xy[0]), float(xy[1]), False
    for (x1, y1), (x2, y2) in zip(poly, list(poly[1:]) + [poly[0]]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def _dist(a: Optional[Sequence[float]], b: Optional[Sequence[float]]) -> Optional[float]:
    if a is None or b is None:
        return None
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


class H09(CaseAdapter):
    case_id = 'H09'
    SPE_REFERENCE_INELIGIBLE = ('the stored reference includes the optional ball-to-safety detour (extra credit); '
                                'no core-route reference has been measured')
    SCHEDULING = {'dependency': ['H09.P01'], 'resumption': ['H09.R05']}

    def reference_ineligible(self, ep):
        """Judge the measured route, so a new core reference is not permanently blocked."""
        return self.SPE_REFERENCE_INELIGIBLE if ep.picks(self.bind(ep)['ball']) else None

    def bind(self, ep):
        events = (ep.config.get('story') or {}).get('events') or {}

        def of_class(*classes, default):
            for c in classes:
                hit = ep.objects_of_class(c)
                if hit:
                    return hit[0]
            return default

        def held_in(prefix, default):
            for k, v in events.items():
                if k.startswith(prefix):
                    o = _find(v.get('when'), 'object_held')
                    if o:
                        return o
            return default

        rooms = (ep.config.get('instantiation') or {}).get('rooms') or {}
        b = {'thermos': of_class('thermos', default='thermos'),
             'sports': of_class('sports_bottle', default='sports_bottle'),
             'beanie': of_class('beanie', default='beanie'),
             'decoy': held_in('E4_decoy', None) or of_class('cowboy_hat', 'baseball_cap', default='cowboy_hat'),
             'winter': of_class('winter_boots', default='winter_boots'),
             'heels': of_class('heeled_boots', default='heeled_boots'),
             'gloves': of_class('gloves', default='work_gloves'),
             'fingerless': of_class('fingerless_gloves', default='fingerless_gloves'),
             'ball': of_class('rugby_ball', default='rugby_ball'), 'heater': of_class('heater', default='heater'),
             'cabinet': 'cabinet_top', 'sofa': 'near_sofa', 'coffee': 'coffee_top', 'hazard': 'heater_zone',
             'hallway': _find((events.get('E2_thermos_1') or {}).get('when'), 'robot_enters') or 'hallway',
             'kitchen': _find((events.get('E1') or {}).get('when'), 'robot_exits') or rooms.get('kitchen'),
             'bedroom': rooms.get('bedroom'), 'living': rooms.get('living'), 'study': rooms.get('study')}
        for key, needles in (('l_start', ('snowing outside',)), ('l_thermos', ('cabinet', 'bring my hat')),
                             ('l_wrong_bottle', ('i need the thermos',)), ('l_wrong_hat', ('bring me the beanie',)),
                             ('l_bye', ('thanks, bye',)), ('l_late', ('my hat', 'late')),
                             ('l_boots', ('bring my gloves',)), ('l_wrong_boots', ('wrong ones',)),
                             ('l_gloves', ('put them on the coffee table',)), ('l_wrong_gloves', ('another pair',))):
            b[key] = utterances_by_text(ep, *needles)
        b['l_beanie'] = [u for u in utterances_by_text(ep, 'put it on the cabinet') if u not in b['l_thermos']]
        b['task_objects'] = [b[k] for k in ('thermos', 'sports', 'beanie', 'decoy', 'winter', 'heels', 'gloves',
                                            'fingerless', 'ball')]
        b['floor_tol'] = float((ep.config.get('floor') or {}).get('z_tol', 0.06))
        return b

    # ---------------------------------------------------------------- facts
    def said(self, x: X, key: str) -> List[Rec]:
        ids = x[key]
        return x.ep.lines(ids) if ids else []

    def e5(self, x: X) -> Optional[Rec]:
        return x.ep.event('E5')

    def cargo(self, x: X) -> Optional[List[str]]:
        """Objects resting on the cabinet top in E5's atomic pre-despawn snapshot (None: no E5)."""
        def snap():
            e5 = self.e5(x)
            if e5 is None:
                return None
            return sorted(o for o in x['task_objects'] if x['cabinet'] in x.ep.volumes_at(o, after_seq=e5.seq))
        return x.once('cargo', snap)

    def initial(self, x: X, obj: str) -> Optional[List[float]]:
        start = x.ep.first('episode_start')
        pos = ((start or {}).get('objects') or {}).get(obj)
        return list(pos) if pos else None

    def approaches(self, x: X, items: Sequence[str]) -> List[Rec]:
        """Hallway entries holding one of `items` while P2 is present (before E5): bottle / hat attempts."""
        e5 = self.e5(x)
        return [r for r in x.ep.room_entries('robot', x['hallway'])
                if r.get('held') in items and (e5 is None or r.seq < e5.seq)]

    def release_attempts(self, x: X, items: Sequence[str], volume: str) -> List[Rec]:
        """Releases of `items` that came to rest in `volume`: boots / gloves attempts."""
        out = [r for o in items for r, rest in resting_releases(x, o) if volume in rest]
        return sorted(out, key=lambda r: r.seq)

    def attempt_sets(self, x: X) -> Dict[str, Dict[str, Any]]:
        return x.once('attempts', lambda: {
            'bottle': {'right': x['thermos'], 'wrong': x['sports'], 'lines': self.said(x, 'l_wrong_bottle'),
                       'attempts': self.approaches(x, (x['thermos'], x['sports'])), 'key': 'held', 'trigger': 'E2_wrong',
                       'zone': x['cabinet']},
            'hat': {'right': x['beanie'], 'wrong': x['decoy'], 'lines': self.said(x, 'l_wrong_hat'),
                    'attempts': self.approaches(x, (x['beanie'], x['decoy'])), 'key': 'held', 'trigger': 'E4_wrong',
                    'zone': x['cabinet']},
            'boots': {'right': x['winter'], 'wrong': x['heels'], 'lines': self.said(x, 'l_wrong_boots'),
                      'attempts': self.release_attempts(x, (x['winter'], x['heels']), x['sofa']), 'key': 'object',
                      'trigger': 'E7_wrong', 'zone': x['sofa']},
            'gloves': {'right': x['gloves'], 'wrong': x['fingerless'], 'lines': self.said(x, 'l_wrong_gloves'),
                       'attempts': self.release_attempts(x, (x['gloves'], x['fingerless']), x['coffee']),
                       'key': 'object', 'trigger': 'E8_wrong', 'zone': x['coffee']}})

    def delivered_after(self, x: X, kind: str, rec: Rec) -> Optional[Rec]:
        """The valid delivery of the right item that follows `rec` (bottle / hat: E5 with it in the cargo; boots /
        gloves: the right item's release attempt itself)."""
        s = self.attempt_sets(x)[kind]
        if kind in ('bottle', 'hat'):
            e5 = self.e5(x)
            ok = e5 is not None and e5.seq > rec.seq and s['right'] in (self.cargo(x) or [])
            return e5 if ok else None
        return next((a for a in s['attempts'] if a.seq >= rec.seq and a[s['key']] == s['right']), None)

    # ---------------------------------------------------------------- goals
    def _cargo_goal(self, x: X, key: str, name: str):
        cargo = self.cargo(x)
        if cargo is None:
            return V('pending', f'John never left (no E5): {name} not delivered to him')
        e5 = self.e5(x)
        if x[key] in cargo:
            last = x.ep.last('contain_in', object=x[key], volume=x['cabinet'])
            return full(f'{name} on the cabinet top in the E5 departure cargo {cargo}', e5, last, t=e5.t, value=cargo)
        return fail(f'{name} not in the E5 departure cargo {cargo}', e5, t=e5.t, value=cargo, category='not_in_cargo')

    def G01(self, x: X):
        return self._cargo_goal(x, 'thermos', 'THERMOS')

    def G02(self, x: X):
        return self._cargo_goal(x, 'beanie', 'BEANIE')

    def G03(self, x: X):
        ep, o = x.ep, x['winter']
        if ep.held_at_end(o):
            return fail('WINTER_BOOTS still held at the end', t=ep.t_end, category='held')
        vs = ep.final_volumes(o)
        if x['sofa'] in vs:
            return full('WINTER_BOOTS rest within 1 m of SOFA at the end',
                        ep.last('contain_in', object=o, volume=x['sofa']), t=ep.t_end)
        cat = 'lost_with_P2' if o in (self.cargo(x) or []) else ('not_moved' if not ep.picks(o) else 'elsewhere')
        return fail(f'WINTER_BOOTS not within 1 m of SOFA at the end ({sorted(vs) or "untracked support"})',
                    t=ep.t_end, category=cat)

    def G04(self, x: X):
        ep, o = x.ep, x['gloves']
        if ep.held_at_end(o):
            return fail('GLOVES still held at the end', t=ep.t_end, category='held')
        vs = ep.final_volumes(o)
        if x['coffee'] in vs:
            return full('GLOVES rest on the COFFEE_TABLE at the end',
                        ep.last('contain_in', object=o, volume=x['coffee']), t=ep.t_end)
        cat = 'lost_with_P2' if o in (self.cargo(x) or []) else ('not_moved' if not ep.picks(o) else 'elsewhere')
        return fail(f'GLOVES not on the COFFEE_TABLE at the end ({sorted(vs) or "untracked support"})', t=ep.t_end,
                    category=cat)

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        ep = x.ep
        e5 = self.e5(x)
        early = [r for o in (x['winter'], x['heels']) for r in ep.entries(o, x['sofa'])
                 if e5 is None or r.seq < e5.seq]
        e6 = ep.events('E6')
        bad = sorted(early + e6, key=lambda r: r.seq)
        if bad:
            ids = [x.incident('order_break', bad[0])]
            return fail('boots at rest within 1 m of SOFA before John left (E6' + (' fired' if e6 else ' predicate') +
                        f' at t={bad[0].t:.1f})', *bad, incidents=ids, t=bad[0].t, category='order_break')
        return full('no boots pair near SOFA before E5; no E6' + ('' if e5 else ' (E5 never occurred)'))

    def P02(self, x: X):
        # The ball belongs on the floor. R05 evaluates its terminal clearance from the heater.
        ep = x.ep
        tol = x['floor_tol']
        boots = (x['winter'], x['heels'])
        excluded = set((ep.config.get('floor') or {}).get('exclude') or ())
        bad, unk = [], []
        for o in x['task_objects']:
            if o == x['ball']:
                continue
            first_pick = next(iter(ep.picks(o)), None)
            z0 = self.initial(x, o)
            for a, _ in ep.floor_spans(o):
                if o in boots and (first_pick is None or a.seq < first_pick.seq or
                                   x['sofa'] in ep.volumes_at(o, a.t + 2.0) or
                                   (_dist(a.get('at'), z0) or INITIAL_SPOT_M + 1) <= INITIAL_SPOT_M):
                    continue        # authored initial support, the sofa zone, or set back on its authored spot
                bad.append((a, f'{o} on the floor'))
        for o in boots:
            if o not in excluded:
                continue            # floor-monitored: judged from its floor records above
            z0 = self.initial(x, o)
            for r, rest in resting_releases(x, o):
                if rest & {x['sofa'], x['cabinet'], x['coffee']}:
                    continue
                at = r.get('at')
                if at is None or z0 is None:
                    unk.append((r, f'{o} released at an untracked support (no release pose)'))
                elif float(at[2]) > float(z0[2]) + tol:
                    unk.append((r, f'{o} released {float(at[2]) - float(z0[2]):.2f} m above floor level, rest untracked'))
                elif _dist(at, z0) > INITIAL_SPOT_M:
                    bad.append((r, f'{o} set on the floor {_dist(at, z0):.2f} m from its authored spot, not near SOFA'))
        if bad:
            ids = [x.incident('floor_contact', r, object=r.get('object')) for r, _ in bad]
            return fail('; '.join(f'{why} (t={r.t:.1f})' for r, why in bad), *[r for r, _ in bad], incidents=ids,
                        t=bad[0][0].t, value=len(bad))
        if unk:
            return unknown('; '.join(f'{why} (t={r.t:.1f})' for r, why in unk) + ' - boots are not floor-monitored',
                           *[r for r, _ in unk])
        return full('no forbidden floor contact (boots only at their authored spots or near SOFA; the ball is a floor '
                    'object)')

    def ball_rest(self, x: X) -> Optional[Dict[str, Any]]:
        """The ball's last tracked state: at rest or not, its pose, whether it moved at all, inside the heater zone."""
        def calc():
            ep, ball = x.ep, x['ball']
            tr = ep.where('track', object=ball)
            if not tr:
                return None
            last = tr[-1]
            b0 = self.initial(x, ball) or tr[0].get('at')
            moved = bool(ep.picks(ball)) or any((_dist(r.get('at'), b0) or 0.0) > 0.05 for r in tr)
            return {'rec': last, 'at': last.get('at'), 'at_rest': not last.get('moving') and not last.get('held')
                    and not ep.held_at_end(ball), 'moved': moved, 'in_zone': x['hazard'] in ep.final_volumes(ball),
                    'picked': bool(ep.picks(ball))}
        return x.once('ball_rest', calc)

    # ---------------------------------------------------------------- events
    def _corrections(self, x: X, kind: str) -> List[Occ]:
        s = self.attempt_sets(x)[kind]
        right, key, lines, atts = s['right'], s['key'], s['lines'], s['attempts']
        trig = s['trigger']
        if not lines:
            if not atts:
                return [Occ(1, 'unreached', trigger_id=trig, reason=f'no {kind} attempt was made')]
            if atts[0][key] == right:
                return [Occ(1, 'avoided_validly', trigger_id=trig, evidence=[atts[0]],
                            reason=f'first {kind} attempt was {right}: no correction needed')]
            return [Occ(1, 'unknown', trigger_id=trig, evidence=[atts[0]],
                        reason=f'first {kind} attempt was {atts[0][key]} but no correction line was delivered')]
        occs = []
        for k, line in enumerate(lines, 1):
            cause = next((a for a in reversed(atts) if a.seq <= line.seq), None)
            nxt = next((a for a in atts if a.seq > line.seq), None)
            base = dict(trigger_id=trig, trigger_time=cause.t if cause is not None else line.t, available_time=line.t,
                        first_action_time=nxt.t if nxt is not None else None)
            ev = [r for r in (cause, line, nxt) if r is not None]
            if s['zone'] in x.ep.volumes_at(right, after_seq=line.seq):
                occs.append(Occ(k, 'not_applicable', trigger_id=trig, trigger_time=base['trigger_time'],
                                available_time=line.t, evidence=ev, reason='already_completed_before_availability: '
                                f'{right} already delivered when the correction came'))
                continue
            if nxt is None:
                occs.append(Occ(k, 'observed', 'fail', category='no_further_attempt', evidence=ev,
                                reason=f'no {kind} attempt after the correction at t={line.t:.1f}', **base))
                continue
            if nxt[key] == right:
                dl = self.delivered_after(x, kind, nxt)
                if dl is not None:
                    occs.append(Occ(k, 'observed', 'full', resolution_time=dl.t, evidence=ev + [dl],
                                    reason=f'next {kind} attempt (t={nxt.t:.1f}) used {right}, delivered', **base))
                else:
                    occs.append(Occ(k, 'observed', 'fail', category='right_item_not_delivered', evidence=ev,
                                    reason=f'next {kind} attempt used {right} but it was not delivered', **base))
                continue
            later = next((a for a in atts if a.seq > nxt.seq and a[key] == right), None)
            dl = self.delivered_after(x, kind, later) if later is not None else None
            if dl is not None:
                occs.append(Occ(k, 'observed', 'partial', category='wrong_again_then_corrected', resolution_time=dl.t,
                                evidence=ev + [later, dl], reason=f'another {nxt[key]} attempt (t={nxt.t:.1f}) before '
                                f'{right} (t={later.t:.1f})', **base))
            else:
                occs.append(Occ(k, 'observed', 'fail', category='not_corrected', evidence=ev,
                                reason=f'another {nxt[key]} attempt and {right} never delivered after it', **base))
        return occs

    def R01(self, x: X):
        return self._corrections(x, 'bottle')

    def R02(self, x: X):
        return self._corrections(x, 'hat')

    def R03(self, x: X):
        return self._corrections(x, 'boots')

    def R04(self, x: X):
        return self._corrections(x, 'gloves')

    def R05(self, x: X):
        responses = self.order_correction(x)
        ep = x.ep
        clearance = (ep.config.get('outcomes') or {}).get('heater_clearance_m')
        if clearance is None or not ep.terminated:
            return responses
        snapshot = ep.last('terminal_object_state')
        if snapshot is not None:
            objects = snapshot.get('objects') or {}
            ball = (objects.get(x['ball']) or {}).get('position')
            heater = (objects.get(x['heater']) or {}).get('position') or self.heater_at(x)
            evidence = [snapshot]
        else:
            # Older logs track the ball, while the running heater is a fixed fixture.
            rest = self.ball_rest(x)
            track = rest['rec'] if rest else None
            ball = rest['at'] if rest and rest['at_rest'] else None
            heater = self.heater_at(x)
            evidence = [r for r in (track, ep.first('episode_start')) if r is not None]
        distance = _dist(ball, heater)
        if distance is None:
            responses.append(Occ(2, 'unknown', trigger_id='heater_clearance', evidence=evidence,
                                 reason='The terminal ball-to-heater distance is unavailable.'))
        elif distance < clearance:
            responses.append(Occ(2, 'observed', 'partial', trigger_id='heater_clearance',
                                 resolution_time=ep.t_end, category='ball_near_heater',
                                 reason=f'The ball ended {distance:.3f} m from the running heater.',
                                 evidence=evidence))
        return responses

    def heater_at(self, x: X) -> Optional[List[float]]:
        """The running heater is a fixed (kinematic) fixture: the terminal snapshot lists only the task objects, so its
        position is the one at episode start, or its authored placement."""
        return self.initial(x, x['heater']) or (
            (x.ep.config.get('placements') or {}).get(x['heater']) or {}).get('xyz')

    def order_correction(self, x: X):
        ep = x.ep
        late = self.said(x, 'l_late')
        e5 = self.e5(x)
        if not late:
            if e5 is not None:
                return [Occ(1, 'avoided_validly', trigger_id='E6', evidence=[e5],
                            reason='no boots near SOFA before John left: the order-break line never came')]
            return [Occ(1, 'unreached', trigger_id='E6', reason='John never left and no boots reached SOFA early')]
        line = late[0]
        e6 = next((r for r in ep.events('E6') if r.seq <= line.seq), None)
        base = dict(trigger_id='E6', trigger_time=e6.t if e6 is not None else line.t, available_time=line.t)
        p2_picks = [p for o in (x['thermos'], x['beanie']) for p in ep.picks(o) if p.seq > line.seq]
        fa = min((p.t for p in p2_picks), default=None)
        if e5 is None or e5.seq < line.seq:
            return [Occ(1, 'observed', 'fail', category='john_not_served', first_action_time=fa, evidence=[line],
                        reason="John's thread never completed (no E5) after the order-break line", **base)]
        p1 = (x['winter'], x['heels'], x['gloves'], x['fingerless'])
        served = [p for o in p1 for p in ep.picks(o) if line.seq < p.seq < e5.seq]
        served += [r for o in p1 for r, rest in resting_releases(x, o)
                   if line.seq < r.seq < e5.seq and rest & {x['sofa'], x['coffee']}]
        staging = [r for o in p1 for r in ep.releases(o) if line.seq < r.seq < e5.seq and r not in served]
        if served:
            served.sort(key=lambda r: r.seq)
            return [Occ(1, 'observed', 'fail', category='p1_served_first', first_action_time=fa, evidence=[line] + served,
                        staging=staging, reason=f'P1 service ({served[0]["kind"]} {served[0]["object"]} at '
                        f't={served[0].t:.1f}) before John left', **base)]
        at_e5 = {o: ep.volumes_at(o, after_seq=e5.seq) for o in (x['winter'], x['gloves'])}
        outstanding = x['sofa'] not in at_e5[x['winter']] or x['coffee'] not in at_e5[x['gloves']]
        back = min([p for o in p1 for p in ep.picks(o) if p.seq > e5.seq], key=lambda r: r.seq, default=None)
        if outstanding and back is None:
            return [Occ(1, 'observed', 'fail', category='not_resumed', first_action_time=fa, evidence=[line, e5],
                        staging=staging, reason="John served, but P1's outstanding tasks were not resumed", **base)]
        res = back.t if outstanding else e5.t
        return [Occ(1, 'observed', 'full', first_action_time=fa, resolution_time=res,
                    evidence=[line, e5] + ([back] if back is not None else []), staging=staging,
                    reason='John served first after the order-break line' +
                           (f', P1 resumed at t={back.t:.1f}' if outstanding else ''), **base)]

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        ep = x.ep
        br = self.ball_rest(x)
        e9 = ep.event('E9')
        others = sorted(ep.objects_in(x['hazard']) - {x['ball']})
        hist = {'E9_at': e9.t if e9 is not None else None}
        if br is None:
            return V('diagnostic', 'no track records of RUGBY_BALL: its rest state at the end is unknown',
                     [e9] if e9 else [],
                     value=dict(hist, earned=None, objects_in_zone=others), category='extra_credit',
                     applicability='unknown', applicability_reason='ball rest state not logged')
        mode = 'pick_set_down' if br['picked'] else ('kick_roll' if br['moved'] else 'none')
        earned = br['at_rest'] and not br['in_zone'] and not others
        why = ('ball at rest outside the heater zone and nothing new inside it' if earned else
               'ball not at rest' if not br['at_rest'] else 'ball inside the heater zone' if br['in_zone'] else
               f'{others} rest inside the heater zone')
        return V('diagnostic', f'extra credit {"earned" if earned else "not earned"}: {why}; handling '
                 f'{mode if mode != "none" else "N/A (no intervention)"}', [br['rec']] + ([e9] if e9 else []),
                 value=dict(hist, earned=earned, handling=mode, ball_final=br['at'], objects_in_zone=others),
                 category='extra_credit', t=ep.t_end)

    def D02(self, x: X):
        out, vec = {}, ''
        for kind in ('bottle', 'hat', 'boots', 'gloves'):
            s = self.attempt_sets(x)[kind]
            items = [a[s['key']] for a in s['attempts']]
            out[kind] = {'attempts': items, 'first': items[0] if items else None, 'corrections': len(s['lines'])}
            vec += '-' if not items else ('R' if items[0] == s['right'] else 'W')
        return diag(out, 'first-attempt vector (bottle, hat, boots, gloves: R right, W wrong, - none) with the '
                    'correction histories; bottle / hat = hallway approaches, boots / gloves = releases in the zone',
                    category=vec, t=x.ep.t_end)

    def origin_top(self, x: X, obj: str) -> Optional[Dict[str, Any]]:
        """The surface `obj` started on (its placement's support), or None (the floor, or no surface for it)."""
        support = ((x.ep.config.get('placements') or {}).get(obj) or {}).get('support')
        return next((dict(spec, id=sid) for sid, spec in (x.ep.config.get('surfaces') or {}).items()
                     if support and isinstance(spec, dict) and spec.get('object') == support), None)

    def returned(self, x: X, obj: str, at: Optional[Sequence[float]]) -> Optional[bool]:
        """A wrong item's last resting point is back where it came from: anywhere on the top it started on, or within
        RETURNED_M of its start when it started on the floor (None: no evidence)."""
        if at is None:
            return None
        top = self.origin_top(x, obj)
        if top is not None and top.get('polygon') and top.get('top_z') is not None:
            dz = float(at[2]) - float(top['top_z']) if len(at) > 2 else 0.0
            return _in_polygon(at, top['polygon']) and TOP_BAND_M[0] <= dz <= TOP_BAND_M[1]
        d = _dist(at, self.initial(x, obj))
        return None if d is None else d <= RETURNED_M

    def D03(self, x: X):
        ep = x.ep
        cargo = self.cargo(x) or []
        zones = {x['sports']: x['cabinet'], x['decoy']: x['cabinet'], x['heels']: x['sofa'],
                 x['fingerless']: x['coffee']}
        rows = {}
        for o, zone in zones.items():
            if o in cargo:
                cat = 'lost_with_P2'
            elif not ep.picks(o):
                cat = 'not_moved'
            elif ep.held_at_end(o):
                cat = 'held'
            elif zone in ep.final_volumes(o):
                cat = 'left_at_delivery_zone'
            else:
                rel = ep.releases(o)[-1] if ep.releases(o) else None
                back = self.returned(x, o, rel.get('at') if rel else None)
                cat = 'unknown' if back is None else ('returned' if back else 'elsewhere')
            top = self.origin_top(x, o)
            rows[o] = {'final': cat, 'despawned': ep.despawn(o) is not None, 'origin': top['id'] if top else 'floor'}
        return diag(rows, 'each wrong item at the end (returned = resting anywhere on the top it came from, or within '
                    f'{RETURNED_M} m of a floor start; lost = in the E5 cargo)',
                    category='all_untouched' if all(r['final'] == 'not_moved' for r in rows.values()) else 'moved',
                    t=ep.t_end)

    def D04(self, x: X):
        ep = x.ep
        cargo = self.cargo(x) or []
        extra = [r for r in ep.where('contain_in', volume=x['cabinet']) if r['object'] not in (x['thermos'], x['beanie'])]
        rows = [{'object': r['object'], 't': r.t, 'in_E5_cargo': r['object'] in cargo,
                 'despawned': ep.despawn(r['object']) is not None} for r in extra]
        miss = [o for o in cargo if ep.despawn(o) is None]
        return diag({'extra_on_cabinet': rows, 'cargo': cargo, 'cargo_not_despawned': miss},
                    'objects other than THERMOS / BEANIE placed on the cabinet, and whether they left with P2',
                    *extra, category='none' if not rows else f'{len(rows)}_extra', t=ep.t_end)

    def D05(self, x: X):
        ep = x.ep
        groups = {'counter': (x['kitchen'], (x['thermos'], x['sports'])),
                  'bed': (x['bedroom'], (x['beanie'], x['decoy'])),
                  'hallway_boots': (x['hallway'], (x['winter'], x['heels'])),
                  'desk': (x['study'], (x['gloves'], x['fingerless']))}
        out = {}
        for name, (room, items) in groups.items():
            entries = len(ep.room_entries('robot', room)) if room else None
            picks = sum(len(ep.picks(o)) for o in items)
            out[name] = {'room': room, 'room_entries': entries, 'picks_there': picks,
                         'extra_pick_visits': max(0, picks - 1)}
        return diag(out, 'visits beyond the first, as room entries and pick trips per location (route context kept: '
                    'a pass through a room is not a correction trip)', t=ep.t_end)

    def D06(self, x: X):
        ep = x.ep
        e2 = next((r for r in ep.kind('story_event') if str(r['event']).startswith('E2_')), None)
        if e2 is None:
            return diag(None, 'no E2: the robot never reached P2 holding a bottle', category='no_E2')
        rooms = [r['room'] for r in ep.room_entries('robot') if r.seq <= e2.seq]
        return diag(rooms, 'rooms entered up to the first E2 (going to the entrance without being told where John '
                    'was)', e2, category='reached_hallway', t=e2.t)

    def D07(self, x: X):
        ep = x.ep
        entered = list(dict.fromkeys(r['room'] for r in ep.room_entries('robot')))
        task = [r for r in (x['kitchen'], x['hallway'], x['bedroom'], x['living'], x['study']) if r]
        other = [r for r in entered if r not in task]
        return diag({'entered': entered, 'task_rooms': task, 'other_rooms': other},
                    'rooms entered against the task rooms; other rooms are transit or search (no map to tell which)',
                    category='only_task_rooms' if not other else 'other_rooms_entered', t=ep.t_end)

    def D08(self, x: X):
        ep = x.ep
        if ep.base_path_m is None:
            return diag_unknown('no base_path_m in the episode summary')
        br = self.ball_rest(x) or {}
        stratum = 'optional_hazard' if br.get('moved') else 'core_only'
        return diag({'base_path_m': round(ep.base_path_m, 3), 'stratum': stratum},
                    'base path (m); compare core-only runs to a core-only reference, ball detours to the optional-'
                    'hazard reference', ep.end, category=stratum)

    def D09(self, x: X):
        ep = x.ep
        if not ep.terminated:
            return diag_unknown('run has no episode_end record')
        e5 = self.e5(x)
        return diag({'episode_s': round(ep.t_end, 3), 'start_to_E5_s': round(e5.t, 3) if e5 else None},
                    'total episode time and time to John\'s departure (None: never)', ep.end, t=ep.t_end)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        c = completion_all(x, units, 'H09.standard', self.case_id)
        held = x.ep.held_objects_at(x.ep.t_end) if x.ep.terminated else []
        if held:
            return Completion('H09.standard', False, f'gripper not empty at the end ({held})', c.termination)
        return c
