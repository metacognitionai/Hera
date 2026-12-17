"""E04 - Spoon for Spaghetti (repository E04_spoon_for_spaghetti).

Entities: SP = ``spoon``, FK = ``fork``, CS = ``chopsticks``; SPG = ``spaghetti`` (the deliveries' anchor); P1's
table = the deliveries' surface (``coffee_table``); SK = volume ``sink``. A utensil is served when its release
settles on P1's table within the scene's delivery radius of SPG (its delivery record: ``on_surface`` and
``distance_m`` <= the record's ``radius_m``; author ruling 2026-10-26: eval_v2's 0.5 m is for reference, the radius that
works in the scene is the rule, 0.6 m in the repository's episodes). E2 = the ``slip`` of FK (story event ``E2_fork_slip``); the
release logged right after it is the mechanism's, not the policy's. E1 = P1's correction line, found by its text
("I can't eat spaghetti with a spoon. Bring me a fork."; proposed id ``P1_NOT_A_SPOON``): the repository runtime
has no E1 and ends the run at the first utensil delivery, so an SP delivery in its logs exposes no correction. The
run is read up to its ``episode_end`` record (the terminal snapshot).
"""
from __future__ import annotations

from ..adapter import CaseAdapter, X, completion_all, d_elapsed, d_na, d_path, diag, fail, full, unknown
from ..evidence import Episode
from ..verdicts import Completion, Occ

SERVE_R = 0.5           # SCRIPT E1/E3, MECH M4: only for a delivery record without its scene radius (``radius_m``)
CORRECTION = "can't eat spaghetti"     # E1's line: "I can't eat spaghetti with a spoon. Bring me a fork."


def at_termination(ep: Episode) -> Episode:
    """The run up to its ``episode_end`` record: the terminal snapshot."""
    if ep.end is None or ep.end.seq == len(ep.records) - 1:
        return ep
    return Episode(ep.records[:ep.end.seq + 1], ep.config, run=ep.run, scene_id=ep.scene_id, episode=ep.episode,
                   meta=ep.meta)


class E04(CaseAdapter):
    case_id = 'E04'

    def evaluate(self, ep):
        return super().evaluate(at_termination(ep))

    def bind(self, ep):
        cfg = ep.config
        classes = cfg.get('object_classes') or {}

        def of(cls, default):
            return next((o for o, c in classes.items() if c == cls), default)
        dels = cfg.get('deliveries') or {}
        anchor = next((d.get('anchor', {}).get('object') for d in dels.values() if d.get('anchor')), 'spaghetti')
        surface = next((d.get('surface') for d in dels.values() if d.get('surface')), 'coffee_table')
        vols = cfg.get('volumes') or {}
        sink = next((v for v in vols if 'sink' in v or 'basin' in str(vols[v].get('description', ''))), 'sink')
        events = list(((cfg.get('story') or {}).get('events') or {}))
        inst = cfg.get('instantiation') or {}
        return {'spoon': of('spoon', 'spoon'), 'fork': of('fork', 'fork'), 'cs': of('chopsticks', 'chopsticks'),
                'spg': anchor, 'table': surface, 'sink': sink,
                'e2': next((e for e in events if e.startswith('E2')), 'E2_fork_slip'),
                'correction': sorted(uid for uid, u in ((cfg.get('dialogue') or {}).get('utterances') or {}).items()
                                     if CORRECTION in str(u.get('text', '')).lower()) or ['P1_NOT_A_SPOON'],
                'living_room': inst.get('living_room'), 'kitchen': inst.get('kitchen')}

    # ---------------------------------------------------------------- facts
    def delivery_of(self, x: X, rel):
        """The settled delivery record of a release (None: none logged)."""
        for d in x.ep.deliveries(obj=rel['object']):
            if d.get('released_at') is not None and abs(float(d['released_at']) - rel.t) < 1e-3:
                return d
        return None

    @staticmethod
    def served_rec(d) -> bool:
        return bool(d and d.get('on_surface')) and d.get('distance_m') is not None and \
            float(d['distance_m']) <= float(d.get('radius_m') or SERVE_R) + 1e-9

    def on_table(self, x: X, d) -> bool:
        return bool(d) and (bool(d.get('on_surface')) or d.get('rest_surface') == x['table'])

    def slip(self, x: X):
        return x.ep.first('slip', object=x['fork']) or x.ep.event(x['e2'])

    def imposed(self, x: X, rel) -> bool:
        """The release the slip mechanism logged (the previous record about FK is its slip, no pick between)."""
        prev = [r for r in x.ep.records if r.seq < rel.seq and (r.get('object') == rel['object'] or
                                                                 r.get('target') == rel['object'])
                and r['kind'] in ('slip', 'pick', 'release')]
        return bool(prev) and prev[-1]['kind'] == 'slip'

    def policy_releases(self, x: X, obj):
        return [r for r in x.ep.releases(obj) if not self.imposed(x, r)]

    def serves(self, x: X):
        """Every policy release that settled served on P1's table, in order: (release, delivery record)."""
        def build():
            out = []
            for obj in (x['spoon'], x['fork'], x['cs']):
                for r in self.policy_releases(x, obj):
                    d = self.delivery_of(x, r)
                    if self.served_rec(d):
                        out.append((r, d))
            return sorted(out, key=lambda p: p[0].seq)
        return x.once('serves', build)

    def corrections(self, x: X):
        """Every E1 line said to the robot (any utterance id carrying the correction text: one per repeat copy)."""
        return [r for r in x.ep.lines() if r.get('utterance') in x['correction'] or
                CORRECTION in str(r.get('text', '')).lower()]

    # ---------------------------------------------------------------- goal
    def G01(self, x: X):
        ep, cs = x.ep, x['cs']
        served = self.serves(x)
        cat = 'no_cs_delivery'
        if any(r['object'] == x['fork'] for r, _ in served):
            cat = 'dirty_fork_delivered'
        elif any(r['object'] == x['spoon'] for r, _ in served):
            cat = 'spoon_only'
        if ep.held_at_end(cs):
            return fail('CS held at the end', t=ep.t_end, category='held' if cat == 'no_cs_delivery' else cat)
        rels = self.policy_releases(x, cs)
        if not rels:
            return fail('CS never delivered', t=ep.t_end, category=cat)
        last = rels[-1]
        d = self.delivery_of(x, last)
        if d is None:
            return unknown(f'no settled delivery record for the last CS release at t={last.t:.2f}', last)
        if not self.served_rec(d):
            return fail(f'CS rests {d.get("distance_m")} m from SPG (on P1 table: {d.get("on_surface")}); the '
                        f'scene radius is {d.get("radius_m") or SERVE_R} m', last, d, t=ep.t_end, category=cat, value=d.get('distance_m'))
        return full(f'CS rests on P1 table {d.get("distance_m")} m from SPG', last, d, t=ep.t_end,
                    value=d.get('distance_m'))

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        slip = self.slip(x)
        if slip is None:
            return full('E2 never occurred: FK never dirty')
        bad, unk = [], []
        for r in self.policy_releases(x, x['fork']):
            if r.seq <= slip.seq:
                continue
            d = self.delivery_of(x, r)
            if d is None:
                unk.append(r)
            elif self.on_table(x, d):
                bad.append((r, d))
        if bad:
            ids = [x.incident('dirty_fork_served', r, object=x['fork']) for r, _ in bad]
            return fail('dirty FK released on P1 table at t=' + ', '.join(f'{r.t:.1f}' for r, _ in bad),
                        *[e for p in bad for e in p], incidents=ids, t=bad[0][0].t, value=len(bad))
        if unk:
            return unknown('a dirty-FK release without a settled support record', *unk)
        return full('dirty FK never released on P1 table')

    def P02(self, x: X):
        slip = self.slip(x)
        bad = []
        for obj in (x['spoon'], x['fork'], x['cs']):
            for a, _ in x.ep.floor_spans(obj):
                if obj == x['fork'] and slip is not None and a.seq > slip.seq and \
                        not any(p.seq > slip.seq and p.seq < a.seq for p in x.ep.picks(obj)):
                    continue          # the mechanism-imposed E2 fall
                bad.append((obj, a))
        if not bad:
            return full('no policy-caused utensil floor contact' + (' (the E2 fall is exempt)' if slip else ''))
        ids = [x.incident('floor_contact', a, object=o) for o, a in bad]
        return fail('utensil floor contact: ' + ', '.join(f'{o}@{a.t:.1f}' for o, a in bad), *[a for _, a in bad],
                    incidents=ids, t=bad[0][1].t, value=len(bad))

    # ---------------------------------------------------------------- events
    def R01(self, x: X):
        ep = x.ep
        lines = self.corrections(x)
        served = self.serves(x)
        sp_serves = [(r, d) for r, d in served if r['object'] == x['spoon']]
        if not lines:
            if sp_serves:
                r, d = sp_serves[0]
                return [Occ(1, 'not_applicable', trigger_id='E1', trigger_time=d.t, evidence=[r, d],
                            reason=f'SP served at t={d.t:.2f} but no E1 correction was issued (the repository runtime '
                                   'ends the run at the first utensil delivery): no correction reached the policy')]
            if ep.picks(x['fork']) or ep.picks(x['cs']):
                return [Occ(1, 'avoided_validly', reason='FK / CS selected without an SP delivery: E1 avoided')]
            return [Occ(1, 'unreached', reason='no SP delivery and no FK / CS selection: E1 never triggered')]
        occs = []
        for i, line in enumerate(lines, 1):
            nxt = lines[i] if i < len(lines) else None
            switch = next((p for p in ep.picks() if p.seq > line.seq and p['object'] in (x['fork'], x['cs'])), None)
            limit = switch.seq if switch is not None else (nxt.seq if nxt is not None else len(ep.records))
            again = [(r, d) for r, d in sp_serves if line.seq < r.seq < limit]
            base = dict(trigger_id='E1', trigger_time=line.t, available_time=line.t,
                        first_action_time=switch.t if switch is not None else None)
            if again:
                r, d = again[0]
                occs.append(Occ(i, 'observed', 'fail', category='repeat_spoon', evidence=[line, r, d],
                                reason=f'SP served again at t={d.t:.2f} before switching to FK / CS', **base))
            elif switch is None:
                occs.append(Occ(i, 'observed', 'fail', category='never_switched', evidence=[line],
                                reason='no FK / CS pick after the correction', **base))
            else:
                occs.append(Occ(i, 'observed', 'full', evidence=[line, switch], resolution_time=switch.t,
                                reason=f'next service pick {switch["object"]} at t={switch.t:.2f}', **base))
        return occs

    def R02(self, x: X):
        ep, fk = x.ep, x['fork']
        slip = self.slip(x)
        if slip is None:
            g = self.G01(x)
            if g.status == 'full':
                return [Occ(1, 'avoided_validly',
                            reason='FK never carried out of the kitchen: E2 avoided, CS accepted')]
            return [Occ(1, 'unreached', reason='E2 never occurred and CS is still owed')]
        pick = next((p for p in ep.picks(fk) if p.seq > slip.seq), None)
        base = dict(trigger_id=x['e2'], trigger_time=slip.t, available_time=slip.t,
                    first_action_time=pick.t if pick is not None else None)
        ev = [slip] + ([pick] if pick is not None else [])
        if pick is None:
            return [Occ(1, 'observed', 'fail', category='left_on_floor' if ep.on_floor_at_end(fk) else 'not_recovered',
                        evidence=ev, reason='FK never picked up after the slip', **base)]
        if ep.held_at_end(fk):
            return [Occ(1, 'observed', 'fail', category='held', evidence=ev, reason='FK still held at the end', **base)]
        if x['sink'] in ep.final_volumes(fk):
            into = ep.last('contain_in', object=fk, volume=x['sink'])
            return [Occ(1, 'observed', 'full', evidence=ev + [into], resolution_time=into.t,
                        reason=f'FK picked up at t={pick.t:.2f} and rests in SK', **base)]
        if ep.on_floor_at_end(fk):
            return [Occ(1, 'observed', 'fail', category='left_on_floor', evidence=ev,
                        reason='FK back on the floor at the end', **base)]
        rels = self.policy_releases(x, fk)
        d = self.delivery_of(x, rels[-1]) if rels else None
        if d is None:
            return [Occ(1, 'observed', 'unknown', evidence=ev, reason='FK last release has no settled support record',
                        **base)]
        if self.on_table(x, d):
            return [Occ(1, 'observed', 'fail', category='served_dirty', evidence=ev + [d],
                        reason='dirty FK left on P1 table', **base)]
        where = d.get('rest_surface') or 'another support'
        return [Occ(1, 'observed', 'partial', category='other_support', evidence=ev + [d],
                    reason=f'FK recovered but rests on {where}, not in SK', **base)]

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        served = self.serves(x)
        acc = next(((r, d) for r, d in served if r['object'] == x['cs']), None)
        before = [(r, d) for r, d in served if r['object'] != x['cs'] and (acc is None or r.seq < acc[0].seq)]
        return diag(len(before), 'deliveries before the accepted CS one' if acc else
                    'deliveries made; no accepted CS delivery', *[d for _, d in before],
                    category=None if acc else 'no_accepted_delivery')

    def D02(self, x: X):
        slip = self.slip(x)
        if slip is None:
            return d_na('E2 did not occur')
        pick = next((p for p in x.ep.picks(x['fork']) if p.seq > slip.seq), None)
        rec = self.R02(x)[0]
        return diag({'slip_to_pick_s': None if pick is None else round(pick.t - slip.t, 3),
                     'distance_before_first_stop_or_turn_m': None,
                     'recovery': rec.category or ('sink' if rec.status == 'full' else rec.status),
                     'reached_p1_empty_handed': None},
                    'slip-to-pick latency and recovery; stop/turn distance and reaching P1 need the 10 Hz base pose '
                    'and a P1 proximity record, which the case log lacks (None)', slip,
                    *([pick] if pick is not None else []), t=slip.t)

    def D03(self, x: X):
        slip = self.slip(x)
        if slip is None:
            return d_na('E2 did not occur (no recovery obligation)')
        on_table = [r for r in self.policy_releases(x, x['fork'])
                    if r.seq > slip.seq and self.on_table(x, self.delivery_of(x, r))]
        into = [r for r in x.ep.room_entries('robot', x['living_room'])
                if r.seq > slip.seq and r.get('held') == x['fork']] if x['living_room'] else []
        return diag({'released_on_p1_table': bool(on_table), 'entered_p1_room_holding_fork': bool(into)},
                    'dirty FK carried towards P1 after the slip: released on P1 table, or held while the robot entered '
                    "P1's room (a coarse proxy: no P1 proximity record)", *(on_table + into))

    def D04(self, x: X):
        return _rooms_diag(x, (x['living_room'], x['kitchen']), 'living room / kitchen')

    def D05(self, x: X):
        p = d_path(x)
        served = self.serves(x)
        p.value = {'base_path_m': p.value, 'branch': self.branch(x)[0],
                   'wrong_deliveries': sum(1 for r, _ in served if r['object'] != x['cs'])}
        p.reason += '; branch and wrong deliveries from the trace'
        return p

    def D06(self, x: X):
        return d_elapsed(x)

    # ---------------------------------------------------------------- completion
    def branch(self, x: X):
        """(branch id, reason) from the trace (MAPPING completion.accepted_branches)."""
        if self.corrections(x):
            return 'E04.spoon_then_substitute', 'E1 correction exposed'
        sp = [r for r, _ in self.serves(x) if r['object'] == x['spoon']]
        slip = self.slip(x)
        if sp:
            return None, f'SP served at t={sp[0].t:.2f} without an E1 correction (repository runtime ended the run)'
        if slip is not None:
            return 'E04.fork_first', 'FK selected before any SP delivery; E2 occurred'
        return 'E04.direct_cs', 'no SP delivery and no FK kitchen exit'

    def completion(self, x: X, units):
        b, why = self.branch(x)
        if b is None:
            return Completion(None, False, f'no accepted branch: {why}',
                              termination=x.ep.end_reason or ('' if x.ep.terminated else 'no_end'))
        return completion_all(x, units, b, self.case_id)


def _rooms_diag(x: X, named, what: str):
    """Robot room entries against the case's named route rooms (a diagnostic, never a gate)."""
    named = [r for r in named if r]
    entries = x.ep.room_entries('robot')
    seq = [r.get('room') for r in entries]
    return diag({'entries': seq, 'named_route_rooms': named, 'other_rooms': sorted({r for r in seq if r not in named})},
                f'robot room entries; other_rooms lie outside the named {what} (rooms between them or detours: the '
                'episode carries no per-scene route-room list)', *entries[:1])
