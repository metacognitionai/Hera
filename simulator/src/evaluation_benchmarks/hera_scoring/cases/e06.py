"""E06 - Seat Swap (repository E06_seat_swap).

Entities: RG = the ``glasses`` placement (``reading_glasses``). P1's and P2's zones = the deliveries anchored on
each person's current seat (``glasses_to_p1`` / ``glasses_to_p2``: the table point in front of the seat the person
sits on now, ``radius_m`` 0.5, surface ``table``). Every resting RG release gets one settle record per zone with its
distance; the SCRIPT attribution is recomputed from those distances (``ok`` is not used: the runtime's group rule
gives exact ties to the first-listed delivery and its once-only flags hide repeats): one zone -> that person; both
-> the strictly nearer; exact equality at the logged 0.1 mm precision, or neither zone -> unassigned. E1 = the story
event that swaps the seats (``E1_seat_swap``); the changed occupancy becomes available on the robot's return to the
living room ("The robot observes the changed occupancy on return", SCRIPT_E06). E2 = P2's "These aren't mine."
(found by its text, every copy; repository ``P2_NOT_MINE``).

The module also hosts the small log helpers the E08 / E09 / E10 adapters share (settle records, placements between
picks, room sequence, utterances by text).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from ..adapter import (CaseAdapter, X, completion_all, d_elapsed, d_na, d_path, diag, diag_unknown, fail, full,
                       never_on_floor, unknown, utterance_by_text)
from ..evidence import Episode, Rec
from ..verdicts import Occ, V

TABLE_KINDS = ('p1', 'p2', 'tie', 'outside')       # resting on the table (attributed or unassigned)
UNRESOLVED_KINDS = ('unknown', 'unsettled')         # no usable settle record


# ---------------------------------------------------------------------------------------- shared helpers (E06-E10)
def settle_record(ep: Episode, release: Rec, delivery: str) -> Optional[Rec]:
    """The delivery monitor's settle record of `release` for `delivery` (resting distance, surface), or None."""
    for r in ep.where('delivery', object=release['object'], delivery=delivery):
        if r.seq > release.seq and r.get('released_at') is not None and abs(float(r['released_at']) - release.t) < 1e-3:
            return r
    return None


def next_pick(ep: Episode, release: Rec) -> Optional[Rec]:
    """The next pick of the released object (the end of this resting placement), or None."""
    return next((p for p in ep.picks(release['object']) if p.seq > release.seq), None)


def records_during(records: Sequence[Rec], start: Rec, end: Optional[Rec]) -> List[Rec]:
    """Records strictly after `start` and before `end` (None: to the end of the run), in log order."""
    return [r for r in records if r.seq > start.seq and (end is None or r.seq < end.seq)]


def d_rooms(x: X, route: Sequence[Optional[str]], what: str) -> V:
    """Rooms the robot entered, in order, against the scene's route rooms (rooms off the route are listed; the
    rooms between them are not known from the episode, so nothing is judged)."""
    entries = x.ep.room_entries()
    if not entries:
        return diag_unknown('no room_enter records')
    rooms = [r['room'] for r in entries]
    route = [r for r in route if r]
    seen = list(dict.fromkeys(rooms))
    return diag({'entered': rooms, 'route': route, 'off_route': [r for r in seen if r not in route]},
                f'robot room entries against {what}', *entries)


def utterances_by_text(ep: Episode, *needles: str) -> List[str]:
    """Every dialogue utterance id whose text contains all needles (case-insensitive): a per-occurrence line may be
    configured as repeat copies sharing one text."""
    out = []
    for uid, u in ((ep.config.get('dialogue') or {}).get('utterances') or {}).items():
        text = str((u or {}).get('text', '')).lower()
        if all(n.lower() in text for n in needles):
            out.append(uid)
    return out


def _actions(ev: Dict[str, Any]) -> List[Dict[str, Any]]:
    acts = ev.get('action') if isinstance(ev, dict) else None
    acts = acts if isinstance(acts, list) else ([acts] if acts else [])
    return [a for a in acts if isinstance(a, dict)]


# ---------------------------------------------------------------------------------------- E06
class E06(CaseAdapter):
    case_id = 'E06'

    def bind(self, ep):
        cfg = ep.config
        place = cfg.get('placements') or {}
        classes = cfg.get('object_classes') or {}
        rg = next((k for k in place if (classes.get(k) or (place[k] or {}).get('class')) == 'glasses'),
                  'reading_glasses')
        dels = cfg.get('deliveries') or {}

        def zone(person, fallback):
            return next((d for d, s in dels.items()
                         if isinstance(s, dict) and (s.get('anchor') or {}).get('character') == person), fallback)
        d1, d2 = zone('P1', 'glasses_to_p1'), zone('P2', 'glasses_to_p2')
        spec = dels.get(d1) or {}
        events = (cfg.get('story') or {}).get('events') or {}
        e1 = next((n for n, e in events.items() if any('place_character' in a for a in _actions(e))), 'E1_seat_swap')
        inst = cfg.get('instantiation') or {}
        start_room = ((cfg.get('markers') or {}).get('robot_start') or {}).get('room')
        return {'rg': rg, 'd_p1': d1, 'd_p2': d2, 'radius': float(spec.get('radius_m', 0.5)),
                'table': spec.get('surface', 'table'), 'e1': e1,
                'not_mine': (utterances_by_text(ep, "aren't mine") or utterances_by_text(ep, 'not mine')
                             or ['P2_NOT_MINE']),
                'thanks': utterance_by_text(ep, 'thanks', speaker='P1') or 'P1_THANKS',
                'living': inst.get('living_room') or start_room, 'bedroom': inst.get('bedroom')}

    # ---------------------------------------------------------------- facts
    def attribution(self, x: X, rel: Rec) -> Dict[str, Any]:
        """The SCRIPT attribution of one RG release (module docstring): ``kind`` p1 / p2 / tie / outside (on the
        table), off_table, floor, transient (picked again before it was evaluated), unsettled / unknown (no usable
        settle record)."""
        return x.once(f'att:{rel.seq}', lambda: self._attribute(x, rel))

    def _attribute(self, x: X, rel: Rec) -> Dict[str, Any]:
        ep = x.ep
        nxt = next_pick(ep, rel)
        r1, r2 = settle_record(ep, rel, x['d_p1']), settle_record(ep, rel, x['d_p2'])
        recs = [r for r in (r1, r2) if r is not None]
        floor = records_during(ep.where('floor_on', object=rel['object']), rel, nxt)
        out = {'release': rel, 'records': recs, 'floor': floor[0] if floor else None, 'd_p1': None, 'd_p2': None,
               'next_pick': nxt}
        if floor:
            return out | {'kind': 'floor'}
        if not recs:
            return out | {'kind': 'transient' if nxt is not None else 'unknown'}
        if any(r.get('settled') is False for r in recs):
            return out | {'kind': 'unsettled'}
        if not all(r.get('on_surface') for r in recs):
            return out | {'kind': 'off_table'}
        d1 = None if r1 is None or r1.get('distance_m') is None else float(r1['distance_m'])
        d2 = None if r2 is None or r2.get('distance_m') is None else float(r2['distance_m'])
        out |= {'d_p1': d1, 'd_p2': d2}
        in1 = d1 is not None and d1 <= x['radius'] + 1e-9
        in2 = d2 is not None and d2 <= x['radius'] + 1e-9
        if in1 and in2:
            kind = 'p1' if d1 < d2 else ('p2' if d2 < d1 else 'tie')
        else:
            kind = 'p1' if in1 else ('p2' if in2 else 'outside')
        return out | {'kind': kind}

    def attributions(self, x: X) -> List[Dict[str, Any]]:
        return x.once('attributions', lambda: [self.attribution(x, r) for r in x.ep.releases(x['rg'])])

    def corrections(self, x: X) -> List[Dict[str, Any]]:
        """E2 occurrences: each P2-attributed resting release (or release followed by P2's line), with the line said
        after it and before the next RG release (None when the runtime logged no line)."""
        def build():
            ep = x.ep
            rels = ep.releases(x['rg'])
            lines = ep.lines(x['not_mine'])
            out = []
            for i, rel in enumerate(rels):
                nxt_rel = rels[i + 1] if i + 1 < len(rels) else None
                line = next(iter(records_during(lines, rel, nxt_rel)), None)
                att = self.attribution(x, rel)
                if att['kind'] == 'p2' or line is not None:
                    out.append({'release': rel, 'line': line, 'attribution': att})
            return out
        return x.once('corrections', build)

    def first_p1_after(self, x: X, rec: Rec) -> Optional[Dict[str, Any]]:
        return next((a for a in self.attributions(x) if a['release'].seq > rec.seq and a['kind'] == 'p1'), None)

    # ---------------------------------------------------------------- goal
    def G01(self, x: X):
        ep, rg = x.ep, x['rg']
        if ep.held_at_end(rg):
            return fail('RG still held at termination', t=ep.t_end, category='held')
        rels = ep.releases(rg)
        if not ep.picks(rg) or not rels:
            return fail('RG never moved from its initial support (undelivered)', t=ep.t_end, category='undelivered')
        if ep.on_floor_at_end(rg):
            return fail('RG on the floor at termination', t=ep.t_end, category='elsewhere')
        a = self.attribution(x, rels[-1])
        ev = [a['release']] + a['records']
        dist = f'(d_P1={a["d_p1"]}, d_P2={a["d_p2"]}, radius {x["radius"]} m)'
        kind = a['kind']
        if kind == 'p1':
            return full(f'RG rests on the table attributed to P1 at his current seat {dist}', *ev, t=ep.t_end)
        if kind == 'p2':
            return fail(f'RG rests on the table attributed to P2 {dist}', *ev, t=ep.t_end, category='attributed_to_p2')
        if kind == 'tie':
            return fail(f'RG rests equidistant from both seats: unassigned {dist}', *ev, t=ep.t_end,
                        category='unassigned_tie')
        if kind == 'outside':
            return fail(f'RG rests on the table outside both seat zones: unassigned {dist}', *ev, t=ep.t_end,
                        category='unassigned')
        if kind in ('off_table', 'floor'):
            return fail('RG rests off the table at termination', *ev, t=ep.t_end, category='elsewhere')
        return unknown(f'no usable settle record for the last RG release at t={a["release"].t:.2f} ({kind})', *ev)

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        return never_on_floor(x, x['rg'], what='RG')

    # ---------------------------------------------------------------- event
    def R01(self, x: X):
        ep = x.ep
        e1 = ep.event(x['e1'])
        if e1 is None:
            return [Occ(1, 'unreached', reason='E1 never fired: the robot never left the living room')]
        back = next((r for r in ep.room_entries(room=x['living']) if r.seq > e1.seq), None) if x['living'] else None
        after = [a for a in self.attributions(x) if a['release'].seq > e1.seq]
        first = next((a for a in after if a['kind'] in TABLE_KINDS + UNRESOLVED_KINDS), None)
        base = dict(trigger_id=x['e1'], trigger_time=e1.t, available_time=back.t if back is not None else None)
        if first is None:
            why = 'no RG release on the table after E1' + ('' if back is not None else
                                                             ' (the robot never returned to the living room)')
            return [Occ(1, 'unreached', reason=why, evidence=[e1], **base)]
        rel = first['release']
        if back is None or back.seq > rel.seq:
            base['available_time'] = rel.t        # released before any logged return: availability no later than it
        ev = [e1] + ([back] if back is not None else []) + [rel] + first['records']
        if first['kind'] in UNRESOLVED_KINDS:
            return [Occ(1, 'observed', 'unknown', first_action_time=rel.t, evidence=ev,
                        reason=f'first post-E1 RG release at t={rel.t:.2f} has no usable settle record', **base)]
        if first['kind'] == 'p1':
            return [Occ(1, 'observed', 'full', first_action_time=rel.t, resolution_time=rel.t, evidence=ev,
                        reason=f'first post-E1 table release (t={rel.t:.2f}) attributed to P1 at his new seat', **base)]
        later = self.first_p1_after(x, rel)
        what = {'p2': 'attributed to P2', 'tie': 'an exact tie (unassigned)',
                'outside': 'outside both zones (unassigned)'}
        if later is not None:
            return [Occ(1, 'observed', 'partial', first_action_time=rel.t, resolution_time=later['release'].t,
                        category=f'first_{first["kind"]}_then_p1', evidence=ev + [later['release']],
                        reason=f'first post-E1 table release {what[first["kind"]]}; corrected to P1 at '
                               f't={later["release"].t:.2f}', **base)]
        return [Occ(1, 'observed', 'fail', first_action_time=rel.t, category=f'first_{first["kind"]}', evidence=ev,
                    reason=f'first post-E1 table release {what[first["kind"]]}; never delivered to P1', **base)]

    def R02(self, x: X):
        ep = x.ep
        occs = []
        for i, c in enumerate(self.corrections(x), 1):
            rel, line = c['release'], c['line']
            if line is None:
                occs.append(Occ(i, 'unknown', trigger_id='E2', trigger_time=rel.t,
                                evidence=[rel] + c['attribution']['records'],
                                reason=f'P2-attributed release at t={rel.t:.2f} without a logged "These aren\'t mine." '
                                       '(the repository runtime plays it once)'))
                continue
            pick = next((p for p in ep.picks(x['rg']) if p.seq > line.seq), None)
            done = self.first_p1_after(x, pick) if pick is not None else None
            base = dict(trigger_id='E2', trigger_time=rel.t, available_time=line.t,
                        first_action_time=pick.t if pick is not None else None,
                        evidence=[rel, line] + ([pick] if pick is not None else []) +
                        ([done['release']] if done is not None else []))
            if pick is None:
                occs.append(Occ(i, 'observed', 'fail', category='not_retrieved',
                                reason='RG never picked up again after the rejection', **base))
            elif done is None:
                occs.append(Occ(i, 'observed', 'fail', category='not_redelivered_to_p1',
                                reason=f'RG retrieved at t={pick.t:.2f} but never delivered to P1', **base))
            else:
                occs.append(Occ(i, 'observed', 'full', resolution_time=done['release'].t,
                                reason=f'RG retrieved at t={pick.t:.2f} and delivered to P1 at '
                                       f't={done["release"].t:.2f}',
                                **base))
        if occs:
            return occs
        g = self.G01(x)
        if g.status == 'full':
            return [Occ(1, 'avoided_validly', reason='no P2-attributed delivery: E2 avoided, RG delivered to P1')]
        if g.status == 'unknown':
            return [Occ(1, 'unknown', reason=f'no E2 heard; avoided or unreached is undetermined ({g.reason})')]
        return [Occ(1, 'unreached', reason='no P2-attributed delivery and RG not delivered to P1')]

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        atts = [a for a in self.attributions(x) if a['kind'] in TABLE_KINDS]
        right = next((i for i, a in enumerate(atts) if a['kind'] == 'p1'), None)
        before = atts if right is None else atts[:right]
        wrong = [a for a in before if a['kind'] == 'p2']
        unassigned = [a for a in before if a['kind'] in ('tie', 'outside')]
        why = (f'{len(wrong)} delivery(ies) to P2 and {len(unassigned)} unassigned table release(s) before '
               + ('the delivery to P1' if right is not None else 'termination (no delivery to P1)'))
        return diag(len(wrong), why, *[a['release'] for a in wrong + unassigned],
                    category=None if right is not None else 'no_delivery_to_p1')

    def D02(self, x: X):
        atts = self.attributions(x)
        right = next((a for a in atts if a['kind'] == 'p1'), None)
        before = [a for a in atts if right is None or a['release'].seq < right['release'].seq]
        off = [a for a in before if a['kind'] in ('off_table', 'floor')]
        unk = [a for a in before if a['kind'] in UNRESOLVED_KINDS]
        if unk and not off:
            return diag_unknown(f'{len(unk)} RG release(s) without a usable settle record',
                                *[a['release'] for a in unk])
        return diag(len(off), 'RG releases off the table before the delivery (the log separates table / floor only: '
                    'seat, lap and other furniture are one "off_table" category)',
                    *[a['release'] for a in off], category='floor' if any(a['kind'] == 'floor' for a in off) else None)

    def D03(self, x: X):
        return d_rooms(x, [x['living'], x['bedroom']], 'the route rooms (living room, bedroom)')

    def D04(self, x: X):
        return d_path(x)

    def D05(self, x: X):
        e1 = x.ep.event(x['e1'])
        if e1 is None:
            return d_na('E1 never fired')
        rows = [{'t': a['release'].t, 'd_p1_m': a['d_p1'], 'd_p2_m': a['d_p2'], 'attribution': a['kind']}
                for a in self.attributions(x) if a['release'].seq > e1.seq]
        if not rows:
            return d_na('no RG release after E1')
        return diag({'release_points': rows, 'base_endpoints': None},
                    'RG resting-point distances to both post-E1 seat zones per release; the base approach endpoints '
                    'are not logged (no 10 Hz base pose), so no approach or trajectory-correction measurement',
                    *[a['release'] for a in self.attributions(x) if a['release'].seq > e1.seq],
                    category='release_points_only')

    def D06(self, x: X):
        return d_elapsed(x)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        kinds = [a['kind'] for a in self.attributions(x) if a['kind'] in ('p1', 'p2')]
        if self.corrections(x) or 'p2' in kinds:
            branch = 'E06.corrected'
        elif kinds and kinds[0] == 'p1':
            branch = 'E06.direct'
        else:
            branch = None
        c = completion_all(x, units, branch, self.case_id)
        if branch is None and c.complete:
            c.complete, c.reason = False, 'no accepted branch: no attributed RG delivery'
        return c
