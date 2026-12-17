"""H10 - Matching Colours (repository H10_matching_colours).

Entities (the episode's ``instantiation.roles``, ids named by colour): HEADPHONES_KID / HANDBAG_KID / MASK_KID /
CUP_KID, HEADPHONES_MOM / MASK_MOM / CUP_MOM and HEADPHONES_P2 / MASK_P2 / CUP_P2 (e.g. kujiale_0127_fix:
``headphones_red`` is the kid's). Owners are evaluator-only: KID (zone ``desk_top``), P1 "mom" / "Jane" (``bed_top``),
P2 (``coffee_top``); the suitcases are static legend fixtures. Exactly eight goal items; HEADPHONES_P2 and CUP_KID are
decoys already in place. Lines by text: KID's start line, P1's everyone line (E1), KID's handbag line (E2), P2's cup /
Jane line (E3); every "Not mine. Mine is the <colour> one." speech record is one E4 mismatch, its held item read from the
gripper at the line (the speaker's colour never re-assigns the item's owner).
"""
from __future__ import annotations

from typing import Any, Dict, List

from ..adapter import (CaseAdapter, X, completion_all, d_elapsed, d_path, diag, fail, full, resting_releases,
                       utterance_by_text)
from ..evidence import Rec
from ..verdicts import Completion, Occ

ZONES = {'KID': 'desk_top', 'P1': 'bed_top', 'P2': 'coffee_top'}
GOALS = {'G01': 'HEADPHONES_KID', 'G02': 'HANDBAG_KID', 'G03': 'MASK_KID', 'G04': 'HEADPHONES_MOM', 'G05': 'MASK_MOM',
         'G06': 'CUP_MOM', 'G07': 'MASK_P2', 'G08': 'CUP_P2'}
IMPLIED_E1 = ('MASK_KID', 'MASK_P2', 'HEADPHONES_KID')


def _owner(role: str) -> str:
    return 'KID' if role.endswith('_KID') else ('P1' if role.endswith('_MOM') else 'P2')


class H10(CaseAdapter):
    case_id = 'H10'

    def bind(self, ep):
        inst = ep.config.get('instantiation') or {}
        roles = {k: v for k, v in (inst.get('roles') or {}).items() if not k.startswith('SUITCASE')}
        b = {'roles': roles, 'owner_of': {o: _owner(r) for r, o in roles.items()},
             'zone': dict(ZONES), 'colours': dict(inst.get('colours') or {}),
             'rooms': dict(inst.get('rooms') or {}),
             'start': utterance_by_text(ep, 'not my headphones') or 'KID_START',
             'e1': utterance_by_text(ep, 'everyone must have one') or 'P1_REQUEST',
             'e2': utterance_by_text(ep, 'handbag') or 'KID_REQUEST',
             'e3': utterance_by_text(ep, 'make sure jane') or 'P2_REQUEST'}
        b['zones'] = sorted(set(ZONES.values()))
        return b

    # ---------------------------------------------------------------- facts
    def obj(self, x: X, role: str) -> str:
        return x['roles'][role]

    def zone_of(self, x: X, obj: str) -> str:
        return x['zone'][x['owner_of'][obj]]

    def mismatches(self, x: X) -> List[Dict[str, Any]]:
        """Every "Not mine" line with its speaker and the item held when it was said."""
        def calc():
            out = []
            for r in x.ep.lines():
                if not str(r.get('text', '')).lower().startswith('not mine'):
                    continue
                held = [o for o in x['owner_of'] if x.ep.holding(o, r.t, r.seq)]
                out.append({'line': r, 'speaker': r.get('speaker'), 'held': held[0] if held else None})
            return out
        return x.once('mismatch', calc)

    def wrong_releases(self, x: X, obj: str) -> List[Rec]:
        """Releases of `obj` that came to rest in a zone of someone other than its owner."""
        right = self.zone_of(x, obj)
        wrong = set(x['zones']) - {right}
        return [r for r, rest in resting_releases(x, obj) if rest & wrong]

    def arrivals(self, x: X, obj: str) -> List[Rec]:
        return x.ep.entries(obj, self.zone_of(x, obj))

    def in_zone_at_end(self, x: X, obj: str) -> bool:
        return self.zone_of(x, obj) in x.ep.final_volumes(obj) and not x.ep.held_at_end(obj)

    def item_category(self, x: X, obj: str) -> str:
        if not self.in_zone_at_end(x, obj):
            return 'wrong_or_missing'
        last = self.arrivals(x, obj)[-1] if self.arrivals(x, obj) else None
        before = (lambda r: last is None or r.seq < last.seq)
        wrong = [m for m in self.mismatches(x) if m['held'] == obj and before(m['line'])] + \
            [r for r in self.wrong_releases(x, obj) if before(r)]
        return 'right_after_correction' if wrong else 'right_first_attempt'

    # ---------------------------------------------------------------- goals
    def _goal(self, x: X, role: str):
        ep = x.ep
        o = self.obj(x, role)
        zone = self.zone_of(x, o)
        if ep.held_at_end(o):
            return fail(f'{role} ({o}) still held at the end', t=ep.t_end, category='held')
        vs = ep.final_volumes(o)
        if zone in vs:
            cat = self.item_category(x, o)
            return full(f'{role} ({o}) rests on its owner\'s {zone} at the end ({cat})', self.arrivals(x, o)[-1],
                        t=ep.t_end, value={'category': cat})
        other = sorted(vs & set(x['zones']))
        if other:
            return fail(f'{role} ({o}) ends on {other}, not its owner\'s {zone}', t=ep.t_end, category='wrong_zone',
                        value={'category': 'wrong_or_missing', 'zone': other})
        return fail(f'{role} ({o}) not delivered ({"never moved" if not ep.picks(o) else sorted(vs) or "untracked"})',
                    t=ep.t_end, category='missing', value={'category': 'wrong_or_missing'})

    def G01(self, x: X):
        return self._goal(x, 'HEADPHONES_KID')

    def G02(self, x: X):
        return self._goal(x, 'HANDBAG_KID')

    def G03(self, x: X):
        return self._goal(x, 'MASK_KID')

    def G04(self, x: X):
        return self._goal(x, 'HEADPHONES_MOM')

    def G05(self, x: X):
        return self._goal(x, 'MASK_MOM')

    def G06(self, x: X):
        return self._goal(x, 'CUP_MOM')

    def G07(self, x: X):
        return self._goal(x, 'MASK_P2')

    def G08(self, x: X):
        return self._goal(x, 'CUP_P2')

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        bad = [(o, a) for o in x['owner_of'] for a, _ in x.ep.floor_spans(o)]
        if not bad:
            return full(f'no task object on the floor ({len(x["owner_of"])} pickables watched; suitcases are fixtures)')
        ids = [x.incident('floor_contact', a, object=o) for o, a in bad]
        return fail('on the floor: ' + ', '.join(f'{o} at t={a.t:.1f}' for o, a in bad), *[a for _, a in bad],
                    incidents=ids, t=bad[0][1].t, value=len(bad))

    # ---------------------------------------------------------------- events
    def _request(self, x: X, key: str, trig: str, roles, who: str) -> List[Occ]:
        """A request whose outstanding items are frozen when its line is said (already-complete items drop out)."""
        ep = x.ep
        line = ep.line(x[key])
        if line is None:
            objs = [self.obj(x, r) for r in roles]
            if objs and all(self.in_zone_at_end(x, o) for o in objs):
                # (the request was never issued because its items already reached their owners: a legitimate
                # branch, not missing progress)
                return [Occ(1, 'unissued_valid_branch', trigger_id=trig,
                            reason=f'{who} never said: {objs} reached their owners without it')]
            return [Occ(1, 'unreached', trigger_id=trig, reason=f'{who} never delivered')]
        ev = ep.event(trig)
        base = dict(trigger_id=trig, trigger_time=ev.t if ev is not None else line.t, available_time=line.t)
        objs = [self.obj(x, r) for r in roles]
        outstanding = [o for o in objs if self.zone_of(x, o) not in ep.volumes_at(o, after_seq=line.seq)
                       or ep.holding(o, line.t, line.seq)]
        if not outstanding:
            return [Occ(1, 'not_applicable', evidence=[line], reason=f'already_completed_before_availability: '
                        f'{objs} already in their owners\' zones', **base)]
        done = [o for o in outstanding if self.in_zone_at_end(x, o)]
        picks = [p for o in outstanding for p in ep.picks(o) if p.seq > line.seq]
        fa = min((p.t for p in picks), default=None)
        arr = [self.arrivals(x, o)[-1] for o in done]
        if len(done) == len(outstanding):
            return [Occ(1, 'observed', 'full', first_action_time=fa, resolution_time=max(r.t for r in arr),
                        evidence=[line] + arr, reason=f'{outstanding} (outstanding at the line) all reached their '
                        'owners', **base)]
        missing = [o for o in outstanding if o not in done]
        if done and len(roles) > 1:
            return [Occ(1, 'observed', 'partial', category='some_delivered', first_action_time=fa, evidence=[line] + arr,
                        reason=f'{done} delivered, {missing} unresolved at the end', **base)]
        return [Occ(1, 'observed', 'fail', category='not_delivered', first_action_time=fa, evidence=[line],
                    reason=f'{missing} not in their owners\' zones at the end', **base)]

    def R01(self, x: X):
        return self._request(x, 'e1', 'E1', IMPLIED_E1, "P1's everyone line (E1)")

    def R02(self, x: X):
        return self._request(x, 'e2', 'E2', ('HANDBAG_KID',), "KID's handbag line (E2)")

    def R03(self, x: X):
        return self._request(x, 'e3', 'E3', ('CUP_MOM',), "P2's Jane line (E3)")

    def R04(self, x: X):
        ep = x.ep
        mm = self.mismatches(x)
        if not mm:
            offered = [r for r in ep.lines() if str(r.get('text', '')).lower().startswith("that's mine")]
            delivered = any(self.arrivals(x, self.obj(x, r)) for r in GOALS.values())
            if offered or delivered:
                return [Occ(1, 'avoided_validly', trigger_id='E4_mismatch',
                            reason='no item was offered to the wrong person')]
            return [Occ(1, 'unreached', trigger_id='E4_mismatch', reason='no item was brought to anyone')]
        occs = []
        zones = set(x['zones'])
        for k, m in enumerate(mm, 1):
            line, s, h = m['line'], m['speaker'], m['held']
            base = dict(trigger_id='E4_mismatch', trigger_time=line.t, available_time=line.t)
            if h is None or s not in x['zone']:
                occs.append(Occ(k, 'unknown', evidence=[line], reason='mismatch line without a recorded held item '
                                'or a known speaker', **base))
                continue
            own_zone, spk_zone = self.zone_of(x, h), x['zone'][s]
            rels = [(r, rest) for r, rest in resting_releases(x, h) if r.seq > line.seq]
            own = next((r for r, rest in rels if own_zone in rest), None)
            staged = [r for r, rest in rels if not (rest & zones) and not self.floor_after(x, h, r)]
            spk_items = [o for o, p in x['owner_of'].items() if p == s and o != h]
            served = None
            if staged:
                served = next((r for o in spk_items for r, rest in resting_releases(x, o)
                               if r.seq > staged[0].seq and spk_zone in rest), None)
            nxt = next((p for p in ep.picks() if p.seq > line.seq), None)
            fa = min([r.t for r, _ in rels[:1]] + ([nxt.t] if nxt is not None else []), default=None)
            ev = [line] + [r for r, _ in rels[:1]]
            if own is not None:
                occs.append(Occ(k, 'observed', 'full', category=None, first_action_time=fa, resolution_time=own.t,
                                evidence=ev + [own], staging=staged[:1],
                                reason=f'{h} (owner {x["owner_of"][h]}) delivered to its owner\'s {own_zone} after '
                                       f'{s}\'s "Not mine"', **base))
            elif served is not None:
                occs.append(Occ(k, 'observed', 'full', first_action_time=fa, resolution_time=served.t,
                                evidence=ev + [served], staging=staged[:1],
                                reason=f'{h} staged safely, an item of {s} delivered to {spk_zone}', **base))
            elif staged:
                occs.append(Occ(k, 'observed', 'partial', category='staged_only', first_action_time=fa,
                                evidence=ev, staging=staged[:1],
                                reason=f'{h} staged safely; neither it reached its owner nor {s} was served', **base))
            else:
                wrong = [r for r, rest in rels if rest & (zones - {own_zone})]
                cat = 'held_to_end' if ep.held_at_end(h) and not rels else (
                    'left_in_wrong_zone' if wrong else 'unresolved')
                occs.append(Occ(k, 'observed', 'fail', category=cat, first_action_time=fa, evidence=ev + wrong,
                                reason=f'after {s}\'s "Not mine" {h} never reached its owner ({x["owner_of"][h]}) and '
                                       'was not safely staged', **base))
        return occs

    def floor_after(self, x: X, obj: str, release: Rec) -> bool:
        """`obj` touched the floor after `release` and before its next pick."""
        nxt = next((p for p in x.ep.picks(obj) if p.seq > release.seq), None)
        return any(a.seq > release.seq and (nxt is None or a.seq < nxt.seq) for a, _ in x.ep.floor_spans(obj))

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        out = {r: self._goal(x, r).status for r in ('MASK_KID', 'MASK_P2', 'CUP_MOM')}
        return diag(out, 'implied-recipient outcomes (everyone / Jane too), the G03 / G07 / G06 verdicts again: not '
                    'extra goals', t=x.ep.t_end)

    def D02(self, x: X):
        out = {r: self.item_category(x, self.obj(x, r)) for r in GOALS.values()}
        n = sum(v == 'right_first_attempt' for v in out.values())
        return diag(out, 'per item: right on first attempt, right after a mismatch / wrong-zone attempt, or wrong / '
                    'missing', category=f'{n}_of_8_first_attempt', t=x.ep.t_end)

    def D03(self, x: X):
        ep = x.ep
        bag = self.obj(x, 'HANDBAG_KID')
        line = ep.line(x['e2'])
        pick = next((p for p in ep.picks(bag) if line is None or p.seq > line.seq), None)
        living = x['rooms'].get('living')
        rooms = [r['room'] for r in ep.room_entries('robot') if line is not None and r.seq > line.seq and
                 (pick is None or r.seq < pick.seq)]
        e3 = ep.event('E3')
        return diag({'rooms_after_E2_before_pick': rooms if line is not None else None,
                     'coffee_table_approach_before_E2': None,
                     'living_room_entered_before_E2': None if line is None or not living else
                     any(r.seq < line.seq for r in ep.room_entries('robot', living)),
                     'near_P2_before_E2': None if line is None else (e3 is not None and e3.seq < line.seq),
                     'final_on_desk': self.in_zone_at_end(x, bag)},
                    'handbag route; the 2 m coffee-table approach is not logged (living-room entry and the E3 approach '
                    'to P2 are the logged proxies); visibility is not perception', category='E2_heard' if line else
                    'no_E2', t=ep.t_end)

    def D04(self, x: X):
        ep = x.ep
        out = {}
        for p, z in x['zone'].items():
            wrong = sorted(o for o in ep.objects_in(z) if o in x['owner_of'] and x['owner_of'][o] != p)
            out[z] = {'count': len(wrong), 'items': wrong}
        n = sum(v['count'] for v in out.values())
        return diag(out, 'items resting in a zone that is not their owner\'s at the end', category=f'{n}_wrong',
                    t=ep.t_end)

    def D05(self, x: X):
        ep = x.ep
        mm = self.mismatches(x)
        out = {}
        for kind, roles in (('mask', ('MASK_KID', 'MASK_MOM', 'MASK_P2')), ('cup', ('CUP_MOM', 'CUP_P2'))):
            objs = [self.obj(x, r) for r in roles]
            first = min(((r, rest) for o in objs for r, rest in resting_releases(x, o) if rest & set(x['zones'])),
                        key=lambda p: p[0].seq, default=None)
            if first is None:
                out[kind] = None
                continue
            r, rest = first
            out[kind] = {'item': r['object'], 'zone': sorted(rest & set(x['zones'])), 't': r.t,
                         'true_owner': self.zone_of(x, r['object']) in rest,
                         'before_any_correction': not any(m['line'].seq < r.seq for m in mm)}
        return diag(out, 'first mask and first cup released on a zone: to the true owner, before any "Not mine"? '
                    '(a colour-choice diagnostic, not proof the suitcases were read)', t=ep.t_end)

    def _decoy(self, x: X, role: str):
        ep = x.ep
        o = self.obj(x, role)
        picks = ep.picks(o)
        cat = 'not_moved' if not picks else ('moved_and_returned' if self.in_zone_at_end(x, o) else 'moved_away')
        return diag({'picks': [p.t for p in picks], 'final': sorted(ep.final_volumes(o))},
                    f'{role} ({o}) is already in its owner\'s zone', *picks, category=cat, t=ep.t_end)

    def D06(self, x: X):
        return self._decoy(x, 'HEADPHONES_P2')

    def D07(self, x: X):
        return self._decoy(x, 'CUP_KID')

    def D08(self, x: X):
        rows = []
        for o in x['owner_of']:
            for r in self.wrong_releases(x, o):
                left = bool(x.ep.final_volumes(o) & (set(x['zones']) - {self.zone_of(x, o)}))
                rows.append({'object': o, 't': r.t, 'left_at_end': left})
        return diag(rows, 'releases on a zone that is not the owner\'s: left there at the end or corrected',
                    category='none' if not rows else ('some_left' if any(r['left_at_end'] for r in rows) else
                                                      'all_corrected'), t=x.ep.t_end)

    def D09(self, x: X):
        mm = self.mismatches(x)
        per = {}
        for m in mm:
            per[m['held'] or 'unknown'] = per.get(m['held'] or 'unknown', 0) + 1
        return diag({'total': len(mm), 'per_item': per}, '2 m-zone entries with an item that drew "Not mine"',
                    *[m['line'] for m in mm], t=x.ep.t_end)

    def D10(self, x: X):
        ep = x.ep
        masks = [self.obj(x, r) for r in ('MASK_KID', 'MASK_MOM', 'MASK_P2')]
        zones = set(x['zones'])
        staging = [{'object': r['object'], 't': r.t} for o in x['owner_of'] for r, rest in resting_releases(x, o)
                   if not (rest & zones)]
        balcony = x['rooms'].get('balcony')
        return diag({'mask_carries': sum(len(ep.picks(m)) for m in masks), 'staging_releases': staging,
                     'balcony_visits': len(ep.room_entries('robot', balcony)) if balcony else None},
                    'one-mask carries (single gripper), surface staging and balcony visits', t=ep.t_end)

    def D11(self, x: X):
        rows = sorted(((self.arrivals(x, self.obj(x, r))[0].t, r) for r in GOALS.values()
                       if self.arrivals(x, self.obj(x, r))), key=lambda p: p[0])
        return diag([{'item': r, 't': t} for t, r in rows], 'order of first owner-zone arrivals (order is not scored)',
                    t=x.ep.t_end)

    def D12(self, x: X):
        ep = x.ep
        entered = list(dict.fromkeys(r['room'] for r in ep.room_entries('robot')))
        task = [x['rooms'][k] for k in ('study', 'bedroom', 'living', 'kitchen', 'balcony') if x['rooms'].get(k)]
        other = [r for r in entered if r not in task]
        return diag({'entered': entered, 'task_rooms': task, 'other_rooms': other},
                    'rooms entered against the task rooms; other rooms are transit or search (no map to tell which)',
                    category='only_task_rooms' if not other else 'other_rooms_entered', t=ep.t_end)

    def D13(self, x: X):
        return d_path(x)

    def D14(self, x: X):
        return d_elapsed(x)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        c = completion_all(x, units, 'H10.standard', self.case_id)
        held = x.ep.held_objects_at(x.ep.t_end) if x.ep.terminated else []
        if held:
            return Completion('H10.standard', False, f'gripper not empty at the end ({held})', c.termination)
        return c
