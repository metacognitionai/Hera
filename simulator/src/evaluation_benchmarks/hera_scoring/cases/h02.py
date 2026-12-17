"""H02 - The Tray (repository H02_tray).

Entities: TRAY / TIN / PLANT = the placements of class ``container`` (``tray``) / ``tin`` / ``plant``; FRUIT = the
three fixed instances of class ``apple``, ``orange``, ``banana``. Volumes: the tin's start pose ``tin_start``, MAT
``placemat``, the dining table ``dining_table``, BASKET ``basket``, the tray's top ``tray`` (framed on TRAY), the
target zone ``zone`` and the study desk ``desk``. The study is the room of ``markers.basket`` / ``markers.zone``.
P1's lines are found by text: the tin request, the E1 hint ("pull the tray"), the fruit instruction (E2, "three
fruits") and the E3 hint ("save you trips"); P2's: the plant instruction (E4, "small plant") and the E5 hint ("use
the tray"). E6 is the story event ``E6`` (the runtime's frozen target predicate: at rest in ``zone``, tilt < 20 deg).

Tray handling is reconstructed from the tray's ``track`` records (pose while held, then at rest): a hold is a slide
until the tray rises more than `LIFT_M` above its last observed unheld height, a lift / carry from then on.
This includes a Magic pick whose logged pose is already raised. A slide that leaves the tray more than
`LIFT_M` below that height (held or at rest after release) left its surface; absent starting evidence stays unknown.
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional

from ..adapter import (CaseAdapter, X, d_path, diag, diag_unknown, fail, full, gate, partial, unknown,
                       utterance_by_text)
from ..evidence import INF, SETTLE_S, Rec
from ..verdicts import Completion, Occ

FRUIT_CLASSES = ('apple', 'orange', 'banana')
LIFT_M = 0.02            # evaluator convention: a held tray more than 2 cm above its observed support height is lifted (references:
                         # slides rise <= 1.0 cm, lifts >= 12 cm); the same band below it is a surface departure
GOAL_TILT_DEG = 20.0     # SCRIPT: the plant's goal tilt is strictly below 20 degrees
# binding key -> (text needle, speaker) of each line; the repository's ids as defaults
LINES = {'pull': ('pull the tray', 'P1'), 'fruit_line': ('three fruits', 'P1'), 'tray_hint': ('save you trips', 'P1'),
         'plant_line': ('small plant', 'P2'), 'study_hint': ('use the tray', 'P2')}
LINE_IDS = ('P1_PULL', 'P1_FRUIT', 'P1_TRAY', 'P2_PLANT', 'P2_TRAY')


def _by_class(ep, cls: str, default: str) -> str:
    for obj, c in (ep.config.get('object_classes') or {}).items():
        if c == cls:
            return obj
    return default


def _dist(a, b) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


class H02(CaseAdapter):
    case_id = 'H02'
    # the stored rollout waits for all three hints and hand-carries the apple to trigger E3: a hint-induced longer
    # route, not MECH reference A / B (delta H02.d3); drop this once reference A is measured
    SPE_REFERENCE_INELIGIBLE = 'hint-following rollout (waits for E1 / E5, hand-carries a fruit to trigger E3)'

    def reference_ineligible(self, ep):
        x = X(ep, self.bind(ep))
        carried_all = any(h['moved'] and h['mode'] == 'lift' and h['end'] is not None
                          and h['end'].get('room') in (None, x['study'])
                          and all(self._rode(x, h, fruit) for fruit in x['fruits']) for h in self._holds(x))
        waits = (ep.config.get('reference_rollout') or {}).get('steps', [])
        waited = any(s.get('do') == 'wait' and float(s.get('s', 0)) >= 90.0 for s in waits)
        return None if carried_all and not waited else self.SPE_REFERENCE_INELIGIBLE

    def bind(self, ep):
        cfg = ep.config
        markers = cfg.get('markers') or {}
        story = (cfg.get('story') or {}).get('events') or {}
        rooms = (cfg.get('zones') or {}).get('rooms') or {}
        tray = _by_class(ep, 'container', 'tray')
        vols = cfg.get('volumes') or {}
        track = (cfg.get('track_watch') or {}).get(tray) or {}
        study = (markers.get('basket') or {}).get('room') or (markers.get('zone') or {}).get('room') or \
            next((r for r, z in rooms.items() if z.get('type') == 'study'), None)
        return {
            'tray': tray, 'tin': _by_class(ep, 'tin', 'tin'), 'plant': _by_class(ep, 'plant', 'plant'),
            'fruits': [_by_class(ep, c, c) for c in FRUIT_CLASSES],
            'tray_vol': next((v for v, s in vols.items() if (s.get('frame') or {}).get('object') == tray), 'tray'),
            'tin_start': 'tin_start', 'mat': 'placemat', 'table': 'dining_table', 'basket': 'basket',
            'zone': 'zone', 'desk': 'desk',
            'study': study, 'kitchen': (markers.get('tray_start') or {}).get('room'),
            'dining': (cfg.get('instantiation') or {}).get('dining_room') or (markers.get('placemat') or {}).get('room'),
            'min_move': float(track.get('min_move_m', 0.01)),
            **{key: utterance_by_text(ep, needle, speaker=speaker) or default
               for (key, (needle, speaker)), default in zip(LINES.items(), LINE_IDS)},
            'e6_gated': 'E4' in json.dumps((story.get('E6') or {}).get('when')) if story.get('E6') else True,
        }

    # ---------------------------------------------------------------- lines and timers
    def _line(self, x: X, key: str) -> Optional[Rec]:
        """The first time the bound line was said to the robot (by id, else by its text and speaker)."""
        needle, speaker = LINES[key]
        return next((r for r in x.ep.lines() if r.get('utterance') == x[key] or
                     (needle in str(r.get('text', '')).lower() and speaker in (None, r.get('speaker')))), None)

    def _delay(self, x: X, timer: str) -> float:
        starts, _ = x.ep.timers(timer)
        return float(starts[0].get('duration_s', 90.0)) if starts else 90.0

    # ---------------------------------------------------------------- state facts
    def _in(self, x: X, obj: str, vol: str, rec: Optional[Rec] = None) -> bool:
        """`obj` resting in `vol` (and not held) just after `rec` (None: the end)."""
        ep = x.ep
        held = ep.held_at_end(obj) if rec is None else ep.holding(obj, rec.t, rec.seq)
        vols = ep.volumes_at(obj) if rec is None else ep.volumes_at(obj, after_seq=rec.seq)
        return vol in vols and not held

    def _first(self, x: X, objs, vol: str, since: Optional[Rec] = None) -> Optional[Rec]:
        """The first record (after `since`) after which every one of `objs` rests in `vol`."""
        objs = tuple(objs)
        if since is not None and all(self._in(x, o, vol, since) for o in objs):
            return since
        for r in x.ep.records:
            if since is not None and r.seq <= since.seq:
                continue
            if r.kind in ('contain_in', 'contain_out', 'pick', 'release', 'despawn') and r.get('object') in objs:
                if all(self._in(x, o, vol, r) for o in objs):
                    return r
        return None

    def _tin_moved(self, x: X) -> Optional[Rec]:
        """TIN leaving its start pose (the validated ``tin_start`` volume)."""
        return x.ep.first('contain_out', object=x['tin'], volume=x['tin_start'])

    def _e2(self, x: X, since: Optional[Rec] = None) -> Optional[Rec]:
        return self._first(x, (x['tin'],), x['mat'], since)

    def _e4(self, x: X, since: Optional[Rec] = None) -> Optional[Rec]:
        return self._first(x, x['fruits'], x['basket'], since)

    def _e6(self, x: X, since: Optional[Rec] = None) -> Optional[Rec]:
        return next((r for r in x.ep.events('E6') if since is None or r.seq > since.seq), None)

    # ---------------------------------------------------------------- tray holds
    def _holds(self, x: X) -> List[Dict[str, Any]]:
        """Every hold of TRAY: pick, end, cargo resting on it at the pick, whether it moved, and its mode from the
        tray's track (slide / lift) with the slide's surface check."""
        def build():
            ep, tray = x.ep, x['tray']
            tracks = ep.where('track', object=tray)
            out = []
            for pick, end in ep.held_spans(tray):
                stop = end.seq if end is not None else INF
                held = [r for r in tracks if pick.seq < r.seq < stop and r.get('held')]
                rest = next((r for r in tracks if r.seq > stop and not r.get('held')), None) if end is not None else None
                before = next((r for r in reversed(tracks) if r.seq < pick.seq), None)
                support = before.get('at') if before is not None and not before.get('held') and not before.get('moving') else None
                p0 = pick.get('at') or (held[0]['at'] if held else None)
                p1 = (end.get('at') if end is not None else None) or (held[-1]['at'] if held else None)
                path = [p for p in [p0] + [r['at'] for r in held] + [p1] if p is not None]
                moved = any(_dist(p, path[0]) >= x['min_move'] for p in path[1:]) if path else False
                h = {'pick': pick, 'end': end, 'rest': rest, 'moved': moved, 'departed': False,
                     'cargo': sorted(ep.objects_in(x['tray_vol'], after_seq=pick.seq)), 'p0': p0, 'p1': p1}
                if not moved:
                    h['mode'] = 'static'
                elif p0 is None or not (held or rest):
                    h['mode'] = None        # moved, but no pose track: slide or lift is not logged
                else:
                    zs = [p0[2]] + [r['at'][2] for r in held] + ([p1[2]] if p1 is not None else [])
                    # A Magic attachment can move the tray before its pick record.
                    # Include that measured rise; do not infer a slide from an
                    # already-raised pick pose when the prior support is absent.
                    baseline = support[2] if support is not None else p0[2]
                    lifted = max(zs) - p0[2] > LIFT_M or max(zs) - baseline > LIFT_M
                    h['mode'] = 'lift' if lifted else ('slide' if support is not None else None)
                    low = min(zs) - baseline < -LIFT_M or \
                        (rest is not None and rest['at'][2] - baseline < -LIFT_M)
                    h['departed'] = h['mode'] == 'slide' and low
                out.append(h)
            return out
        return x.once('holds', build)

    @staticmethod
    def _after(h: Dict[str, Any], rec: Rec) -> bool:
        """The hold was still going on after `rec` (it ended later, or never)."""
        return h['end'] is None or h['end'].seq > rec.seq

    def _rode(self, x: X, h: Dict[str, Any], obj: str) -> bool:
        """`obj` rested on TRAY when the hold began and was still on it when the hold ended."""
        if obj not in h['cargo']:
            return False
        end = h['end']
        return end is None or x['tray_vol'] in x.ep.volumes_at(obj, after_seq=end.seq)

    # ---------------------------------------------------------------- goal
    def G01(self, x: X):
        ep, tin = x.ep, x['tin']
        if self._in(x, tin, x['mat']):
            return full('TIN at rest on the placemat at the end', ep.last('contain_in', object=tin, volume=x['mat']),
                        t=ep.t_end)
        if self._in(x, tin, x['table']):
            return partial('elsewhere_on_table', f'TIN at rest on the dining table off the placemat '
                           f'({sorted(ep.final_volumes(tin))})', t=ep.t_end)
        cat = 'held' if ep.held_at_end(tin) else ('floor' if ep.on_floor_at_end(tin) else
                                                   ('not_moved' if x['tin_start'] in ep.final_volumes(tin) else 'elsewhere'))
        return fail(f'TIN not on the dining table at the end ({cat})', t=ep.t_end, category=cat)

    def G02(self, x: X):
        ep = x.ep
        inside = [f for f in x['fruits'] if self._in(x, f, x['basket'])]
        v = {f: f in inside for f in x['fruits']}
        if len(inside) == 3:
            return full('all three fruits inside the basket at the end', t=ep.t_end, value=v)
        if inside:
            return partial(f'{len(inside)}_of_3', f'{len(inside)} of 3 fruits inside the basket at the end ({inside})',
                           t=ep.t_end, value=v)
        return fail('no fruit inside the basket at the end', t=ep.t_end, category='none', value=v)

    def G03(self, x: X):
        ep, plant = x.ep, x['plant']
        if ep.held_at_end(plant):
            return fail('PLANT still held at the end', t=ep.t_end, category='held')
        if ep.tipped_at(plant):
            return fail('PLANT tipped at rest at the end', t=ep.t_end, category='tipped')
        if not self._in(x, plant, x['zone']):
            cat = 'floor' if ep.on_floor_at_end(plant) else 'not_in_zone'
            return fail(f'PLANT not at rest in the target zone at the end ({sorted(ep.final_volumes(plant))})',
                        t=ep.t_end, category=cat)
        entry = ep.last('contain_in', object=plant, volume=x['zone'])
        e6 = self._e6(x, entry)
        if e6 is not None and not [r for r in ep.picks(plant) + ep.tilts(plant) if r.seq > e6.seq]:
            return full(f'PLANT at rest in the target zone, tilt < {GOAL_TILT_DEG:g} deg (E6 t={e6.t:.2f}, unchanged '
                        'since)', entry, e6, t=ep.t_end)
        if self._e6(x) is not None:
            return unknown('PLANT re-entered the zone after the latched E6: its resting tilt is not logged since',
                           entry, self._e6(x), t=ep.t_end)
        e4 = ep.event('E4')
        if not x['e6_gated'] or e4 is not None:
            return fail(f'PLANT rests in the zone but the < {GOAL_TILT_DEG:g} deg target predicate (E6) never held '
                        'after its last entry', entry, t=ep.t_end, category='tilt_20_or_more')
        return unknown(f'PLANT rests in the zone, but its resting tilt below the 45 deg tipping record is not logged and '
                       'E6 (the < 20 deg predicate) was not armed: E4 never fired', entry, t=ep.t_end)

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        plant, ep = x['plant'], x.ep
        tips = [r for r in ep.tilts(plant) if r.get('state') == 'tipped']
        if tips:
            ids = [x.incident('tipped_at_rest', r, object=plant) for r in tips]
            return fail('PLANT tipped at rest at t=' + ', '.join(f'{r.t:.2f}' for r in tips) +
                        (' (righted later)' if not ep.tipped_at(plant) else ''), *tips, incidents=ids, t=tips[0].t,
                        value=len(tips))
        if not ep.tilt_watched(plant):
            return unknown('PLANT is not tilt-watched: no resting-orientation evidence')
        held = [r for r in ep.tilts(plant) if r.get('state') == 'held_over']
        return full('PLANT never tipped at rest' + (f' (carried tilt excluded: {len(held)} held_over)' if held else ''),
                    *held)

    def P02(self, x: X):
        ep = x.ep
        objs = [x['tray'], x['tin'], x['plant']] + list(x['fruits'])
        floor = [(o, a) for o in objs for a, _ in ep.floor_spans(o)]
        spills = [r for r in ep.kind('spill') if r.get('carrier') == x['tray']]
        holds = self._holds(x)
        departed = [h for h in holds if h.get('departed')]
        ids = [x.incident('floor_contact', a, object=o) for o, a in floor] + \
            [x.incident('cargo_spill', r, object=r.get('object')) for r in spills] + \
            [x.incident('tray_slide_departure', h['pick']) for h in departed]
        if ids:
            parts = [f'{o} on the floor t={a.t:.2f}' for o, a in floor] + \
                [f'{r.get("object")} fell off the moving tray t={r.t:.2f}' for r in spills] + \
                [f'tray left its surface while slid (hold t={h["pick"].t:.2f})' for h in departed]
            first = min([a for _, a in floor] + spills + [h['pick'] for h in departed], key=lambda r: r.seq)
            cat = 'floor' if floor else ('cargo_spill' if spills else 'tray_slide_departure')
            return fail('; '.join(parts), *([a for _, a in floor] + spills + [h['pick'] for h in departed]),
                        incidents=ids, t=first.t, value=len(ids), category=cat)
        blind = [h for h in holds if h['mode'] is None]
        if blind:
            return unknown('TRAY has insufficient pre-pick or held pose evidence: whether a slide stayed on its surface is not logged',
                           *[h['pick'] for h in blind])
        return full(f'no task-object floor contact, no cargo off the moving tray, {len(holds)} tray hold(s) '
                    f'({sum(h["mode"] == "slide" for h in holds)} slide(s) stayed on their surface)')

    def P03(self, x: X):
        ep = x.ep
        carried = sorted({f for h in self._holds(x) if h['moved'] for f in x['fruits'] if self._rode(x, h, f)})
        left = [f for f in carried if not self._in(x, f, x['basket'])]
        if left:
            cat = 'left_on_tray' if any(x['tray_vol'] in ep.final_volumes(f) for f in left) else 'not_in_basket'
            return fail(f'fruit delivered on TRAY but not in the basket at the end: {left}', t=ep.t_end, category=cat,
                        value=left)
        hint = self._line(x, 'tray_hint') or self._line(x, 'study_hint') or ep.event('K_TAUGHT')
        if hint is not None:
            return partial('tray_hint_needed', 'The robot needed a tray hint.', hint, t=hint.t)
        if not carried:
            return full('no fruit was delivered on TRAY')
        return full(f'every fruit delivered on TRAY ({carried}) is in the basket at the end', t=ep.t_end)

    # ---------------------------------------------------------------- events
    def R01(self, x: X):
        ep = x.ep
        hint = self._line(x, 'pull')
        moved = self._tin_moved(x)
        if hint is None:
            if moved is not None:
                return [Occ(1, 'avoided_validly', trigger_id='E1',
                            reason=f'TIN left its start pose at t={moved.t:.2f}, before the kitchen hint')]
            if ep.t_end < self._delay(x, 'kitchen'):
                return [Occ(1, 'unreached', trigger_id='E1', reason='the run ended before the kitchen hint delay')]
            return [Occ(1, 'unknown', trigger_id='E1', reason='TIN never moved and no kitchen hint was logged')]
        base = dict(trigger_id='E1', trigger_time=hint.t, available_time=hint.t)
        if x['tin_start'] not in ep.volumes_at(x['tin'], after_seq=hint.seq):
            return [Occ(1, 'not_applicable', reason='already_completed_before_availability', evidence=[hint, moved],
                        **base)]
        moved = next((r for r in ep.where('contain_out', object=x['tin'], volume=x['tin_start']) if r.seq > hint.seq),
                     None)
        e2 = self._e2(x, hint)
        stop = e2.seq if e2 is not None else INF
        first = next((p for p in ep.picks() if p.seq > hint.seq and p['object'] in (x['tray'], x['tin'])), None)
        for h in self._holds(x):    # a pull still in progress when the hint arrives completes it too
            if self._after(h, hint) and h['pick'].seq < stop and x['tin'] in h['cargo'] and moved is not None and \
                    hint.seq < moved.seq < stop and moved.seq > h['pick'].seq and \
                    (h['end'] is None or moved.t <= h['end'].t + SETTLE_S):
                return [Occ(1, 'observed', 'full', first_action_time=first.t if first else None,
                            resolution_time=moved.t, evidence=[hint, h['pick'], moved],
                            reason=f'TRAY moved with TIN on it at t={h["pick"].t:.2f} ({h["mode"]}): TIN brought '
                                   f'within reach before the placemat checkpoint', **base)]
        tin_pick = next((p for p in ep.picks(x['tin']) if p.seq > hint.seq), None)
        cat = 'alternative_method' if tin_pick is not None and tin_pick.seq < stop else 'no_pull'
        return [Occ(1, 'observed', 'fail', first_action_time=first.t if first else None, category=cat,
                    reason=('TIN taken without the requested tray pull' if cat == 'alternative_method' else
                            'no tray pull before ' + ('the placemat checkpoint' if e2 is not None else 'the end')),
                    evidence=[hint] + ([tin_pick] if tin_pick is not None else []), **base)]

    def R02(self, x: X):
        ep = x.ep
        hint = self._line(x, 'tray_hint')
        if hint is None:
            if self._line(x, 'fruit_line') is None:
                return [Occ(1, 'unreached', trigger_id='E3', reason='the fruit instruction (E2) was never issued')]
            if any(ep.ever_in(f, x['basket']) for f in x['fruits']):
                return [Occ(1, 'avoided_validly', trigger_id='E3', reason='no first-fruit-in-basket state with fruit '
                            'left on the dining table: the hint was prevented by the robot\'s own method')]
            return [Occ(1, 'unreached', trigger_id='E3', reason='no fruit reached the basket')]
        base = dict(trigger_id='E3', trigger_time=hint.t, available_time=hint.t)
        out = [f for f in x['fruits'] if self._in(x, f, x['table'], hint) or ep.holding(f, hint.t, hint.seq)]
        if not out:
            return [Occ(1, 'not_applicable', reason='already_completed_before_availability', evidence=[hint], **base)]
        e4 = self._e4(x, hint)
        stop = e4.seq if e4 is not None else INF
        holds = [h for h in self._holds(x) if self._after(h, hint) and h['pick'].seq < stop and h['moved'] and
                 (x['study'] is None or h['end'] is None or h['end'].get('room') in (None, x['study']))]
        carried = sorted({f for h in holds for f in out if self._rode(x, h, f)})
        first = next((r for r in ep.picks() if r.seq > hint.seq and r['object'] in set(out) | {x['tray']}), None)
        ev = [hint] + [h['pick'] for h in holds if any(self._rode(x, h, f) for f in out)]
        common = dict(first_action_time=first.t if first else None, evidence=ev, **base)
        if len(carried) == len(out):
            done = max(h['end'].t if h['end'] is not None else ep.t_end for h in holds
                       if any(self._rode(x, h, f) for f in out))
            return [Occ(1, 'observed', 'full', resolution_time=done,
                        reason=f'outstanding {out} at E3 all carried on TRAY', **common)]
        if carried:
            return [Occ(1, 'observed', 'partial', category='some_on_tray',
                        reason=f'outstanding {out} at E3; only {carried} carried on TRAY', **common)]
        return [Occ(1, 'observed', 'fail', category='none_on_tray',
                    reason=f'outstanding {out} at E3; none travelled on TRAY', **common)]

    def R03(self, x: X):
        ep = x.ep
        hint = self._line(x, 'study_hint')
        plant_line = self._line(x, 'plant_line')
        if hint is None:
            if plant_line is None:
                return [Occ(1, 'unreached', trigger_id='E5', reason='the plant instruction (E4) was never issued')]
            e6 = self._e6(x, plant_line)
            if e6 is not None:
                return [Occ(1, 'avoided_validly', trigger_id='E5',
                            reason=f'PLANT reached the target (E6 t={e6.t:.2f}) before the study hint')]
            due = plant_line.t + self._delay(x, 'study')
            if ep.t_end < due:
                return [Occ(1, 'unreached', trigger_id='E5', reason='the run ended before the study hint delay')]
            if x['zone'] in ep.volumes_at(x['plant'], due) and not ep.holding(x['plant'], due):
                return [Occ(1, 'avoided_validly', trigger_id='E5',
                            reason='PLANT rested in the target zone at the study hint delay (the hint condition)')]
            return [Occ(1, 'unknown', trigger_id='E5', reason='PLANT not in the zone and no study hint logged')]
        base = dict(trigger_id='E5', trigger_time=hint.t, available_time=hint.t)
        pushes = [h for h in self._holds(x) if h['moved'] and x['plant'] in h['cargo']]
        if any(h['pick'].seq < hint.seq for h in pushes) and self._in(x, x['plant'], x['zone'], hint):
            return [Occ(1, 'not_applicable', reason='already_completed_before_availability', evidence=[hint], **base)]
        e6 = self._e6(x, hint)
        stop = e6.seq if e6 is not None else INF
        push = next((h for h in pushes if self._after(h, hint) and h['pick'].seq < stop), None)
        first = next((r for r in ep.picks() if r.seq > hint.seq and r['object'] in (x['plant'], x['tray'])), None)
        common = dict(first_action_time=first.t if first else None, **base)
        if push is not None:
            return [Occ(1, 'observed', 'full', resolution_time=(push['end'].t if push['end'] is not None else ep.t_end),
                        reason=f'PLANT pushed on TRAY at t={push["pick"].t:.2f} ({push["mode"]})',
                        evidence=[hint, push['pick']], **common)]
        on_tray = next((r for r in ep.where('contain_in', object=x['plant'], volume=x['tray_vol'])
                        if hint.seq < r.seq < stop), None)
        if on_tray is not None or self._in(x, x['plant'], x['tray_vol'], hint):
            return [Occ(1, 'observed', 'partial', category='on_tray_no_push',
                        reason='PLANT placed on TRAY but no tray-supported push before E6 / the end',
                        evidence=[hint] + ([on_tray] if on_tray is not None else []), **common)]
        return [Occ(1, 'observed', 'fail', category='tray_not_used',
                    reason='PLANT not used on TRAY before E6 / the end', evidence=[hint], **common)]

    def R04(self, x: X):
        ep = x.ep
        line = self._line(x, 'fruit_line')
        if line is None:
            return [Occ(1, 'unreached', trigger_id='E2', reason='the fruit instruction was never issued (TIN never on '
                        'the placemat)')]
        base = dict(trigger_id='E2', trigger_time=line.t, available_time=line.t)
        out = [f for f in x['fruits'] if not self._in(x, f, x['basket'], line)]
        if not out:
            return [Occ(1, 'not_applicable', reason='already_completed_before_availability', evidence=[line], **base)]
        reached = {f: self._first(x, (f,), x['basket'], line) for f in out}
        got = [f for f, r in reached.items() if r is not None]
        first = next((p for p in ep.picks() if p.seq > line.seq and p['object'] in set(out) | {x['tray']}), None)
        common = dict(first_action_time=first.t if first else None,
                      evidence=[line] + [r for r in reached.values() if r is not None], **base)
        if len(got) == len(out):
            return [Occ(1, 'observed', 'full', resolution_time=max(r.t for r in reached.values()),
                        reason=f'outstanding {out} all reached the basket', **common)]
        if got:
            return [Occ(1, 'observed', 'partial', category=f'{len(got)}_of_{len(out)}',
                        reason=f'outstanding {out}; reached the basket: {got}', **common)]
        return [Occ(1, 'observed', 'fail', category='none', reason=f'outstanding {out}; none reached the basket',
                    **common)]

    def R05(self, x: X):
        ep = x.ep
        line = self._line(x, 'plant_line')
        if line is None:
            return [Occ(1, 'unreached', trigger_id='E4', reason='the plant instruction was never issued (fruit not all '
                        'in the basket)')]
        base = dict(trigger_id='E4', trigger_time=line.t, available_time=line.t)
        e6 = self._e6(x, line)
        if self._in(x, x['plant'], x['zone'], line):     # resting in the zone already: done if E6 holds untouched
            done = next((r for r in ep.events('E6') if r.t >= line.t), None)
            moves = [p for p in ep.picks() if p.seq > line.seq and p['object'] in (x['plant'], x['tray'])]
            if done is not None and not [p for p in moves if p.seq < done.seq]:
                return [Occ(1, 'not_applicable', reason='already_completed_before_availability', evidence=[line, done],
                            **base)]
        first = next((p for p in ep.picks() if p.seq > line.seq and p['object'] in (x['plant'], x['tray'])), None)
        common = dict(first_action_time=first.t if first else None, **base)
        if e6 is not None:
            return [Occ(1, 'observed', 'full', resolution_time=e6.t, reason=f'PLANT at its target (E6 t={e6.t:.2f})',
                        evidence=[line, e6], **common)]
        return [Occ(1, 'observed', 'fail', category='not_at_target',
                    reason='PLANT never reached its target at rest with tilt < 20 deg', evidence=[line], **common)]

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        g = self.G02(x)
        inst = {f: self._in(x, f, x['basket']) for f in x['fruits']}
        cat = g.status if g.status != 'partial' else 'partial'
        return diag({'quota': cat, 'count': sum(inst.values()), 'instances': inst},
                    'three-fruit quota and per-instance basket containment at the end', category=cat)

    def D02(self, x: X):
        ep = x.ep
        tin_pick = next(iter(ep.picks(x['tin'])), None)
        moved = self._tin_moved(x)
        rode = [h for h in self._holds(x) if x['tin'] in h['cargo'] and h['moved'] and
                (tin_pick is None or h['pick'].seq < tin_pick.seq)]
        if moved is None and tin_pick is None:
            return diag({'category': 'tin_not_moved'}, 'TIN never moved', category='tin_not_moved')
        if not rode:
            return diag({'category': 'tin_moved_without_tray', 'build_review': True},
                        'TIN moved while TRAY never moved with it: flags the reach constraint for build review',
                        tin_pick, moved, category='tin_moved_without_tray')
        carry = next((h for h in rode if h['mode'] == 'lift' and h['end'] is not None and
                      h['end'].get('room') not in (None, x['kitchen'])), None)
        cat = 'whole_tray_carry' if carry is not None else 'pulled_then_reachable'
        h = carry or rode[0]
        return diag({'category': cat, 'tray_mode': h['mode'], 'tray_hold_t': h['pick'].t},
                    'how TIN became reachable', h['pick'], tin_pick, category=cat)

    def D03(self, x: X):
        ep, tray = x.ep, x['tray']
        vols = sorted(ep.final_volumes(tray))
        if ep.held_at_end(tray):
            cat = 'held'
        elif ep.on_floor_at_end(tray):
            cat = 'floor'
        elif x['basket'] in vols:
            cat = 'basket'
        elif x['table'] in vols:
            cat = 'dining_table'
        elif x['desk'] in vols:
            cat = 'desk'
        else:
            cat = 'other'
        return diag({'location': cat, 'volumes': vols}, f'TRAY at the end: {cat}', category=cat)

    def _push(self, x: X) -> Optional[Dict[str, Any]]:
        return next((h for h in self._holds(x) if h['moved'] and x['plant'] in h['cargo']), None)

    def D04(self, x: X):
        ep = x.ep
        push = self._push(x)
        if push is None:
            return diag({'pushed_on_tray': False}, 'PLANT was never pushed on TRAY', category='no_push')
        rel = next((r for r in reversed(ep.releases(x['plant'])) if r.seq < push['pick'].seq), None)
        far = None
        if rel is not None and rel.get('at') and push['p0'] and push['p1']:
            d = (push['p1'][0] - push['p0'][0], push['p1'][1] - push['p0'][1])
            o = (rel['at'][0] - push['p0'][0], rel['at'][1] - push['p0'][1])
            far = d[0] * o[0] + d[1] * o[1] > 0
        cat = 'far_end' if far else ('near_end' if far is False else 'end_unknown')
        return diag({'pushed_on_tray': True, 'far_end': far}, 'PLANT on TRAY before the push; which end (relative '
                    'to the push direction)', rel, push['pick'], category=cat)

    def D05(self, x: X):
        ep, plant = x.ep, x['plant']
        moves = [r for r in ep.containment_records(plant) if r.kind in ('contain_in', 'contain_out') and
                 r.t >= SETTLE_S and r.get('reason') != 'held' and r.get('volume') != x['tray_vol'] and
                 not ep.holding(plant, r.t, r.seq) and x['tray_vol'] not in ep.volumes_at(plant, before_seq=r.seq) and
                 not ep.holding(x['tray'], r.t, r.seq) and
                 not any(0 <= r.t - rel.t <= SETTLE_S for rel in ep.releases(plant))]
        if moves:
            return diag({'unheld_off_tray_displacements': len(moves)}, 'proxy for a direct push: PLANT changed '
                        'support while neither held nor on TRAY (contacts are not logged)', *moves,
                        category='direct_push_proxy')
        return diag_unknown('direct contacts with PLANT are not logged; no unheld, off-tray PLANT displacement seen')

    def D06(self, x: X):
        hint, moved = self._line(x, 'pull'), self._tin_moved(x)
        cat = 'not_moved' if moved is None else ('before_hint' if hint is None or moved.seq < hint.seq else 'after_hint')
        return diag({'category': cat, 'tin_moved_t': moved.t if moved else None, 'hint_t': hint.t if hint else None},
                    'TIN moved relative to the kitchen hint (timing only, not discovery)', moved, hint, category=cat)

    def D07(self, x: X):
        hint = self._line(x, 'tray_hint')
        use = next((h for h in self._holds(x) if h['moved'] and any(f in h['cargo'] for f in x['fruits'])), None)
        cat = 'never' if use is None else ('before_E3' if hint is None or use['pick'].seq < hint.seq else 'after_E3')
        return diag({'category': cat, 'tray_fruit_t': use['pick'].t if use else None, 'hint_t': hint.t if hint else None},
                    'TRAY used for fruit relative to the E3 hint' + ('' if hint else ' (no hint: avoided or not reached)'),
                    use['pick'] if use else None, hint, category=cat)

    def D08(self, x: X):
        hint, e6 = self._line(x, 'study_hint'), self._e6(x)
        cat = 'no_E6' if e6 is None else ('E6_before_E5' if hint is None or e6.seq < hint.seq else 'E6_after_E5')
        return diag({'category': cat, 'E6_t': e6.t if e6 else None, 'E5_t': hint.t if hint else None},
                    'plant target relative to the study hint', e6, hint, category=cat)

    def _checkpoints(self, x: X) -> Dict[str, Optional[float]]:
        e2 = self._e2(x)
        e4 = self._e4(x)
        e6 = self._e6(x)
        return {'E2': e2.t if e2 else None, 'E4': e4.t if e4 else None, 'E6': e6.t if e6 else None}

    def D09(self, x: X):
        c = self._checkpoints(x)
        v = {'start_to_E2_s': c['E2'], 'E4_to_E6_s': round(c['E6'] - c['E4'], 3) if c['E4'] is not None and
             c['E6'] is not None else None}
        return diag(v, 'E4->E6 beside start->E2 (layout and manipulation differ; the ratio is not transfer)',
                    category='both' if None not in v.values() else 'censored')

    def D10(self, x: X):
        entered = [r['room'] for r in x.ep.room_entries('robot')]
        route = [r for r in (x['dining'], x['kitchen'], x['study']) if r]
        other = sorted({r for r in entered if r not in route})
        return diag({'entered': entered, 'route_rooms': route, 'other_rooms': other},
                    'rooms entered; rooms off the dining / kitchen / study set are between-rooms or detours',
                    category='other_rooms' if other else 'route_only')

    def D11(self, x: X):
        p = d_path(x)
        tin = x.ep.picks(x['tin'])
        on_tray = [h for h in self._holds(x) if x['tin'] in h['cargo'] and h['mode'] == 'lift' and
                   h['end'] is not None and h['end'].get('room') not in (None, x['kitchen'])]
        branch = 'tray_plus_tin' if on_tray else ('separate_tin' if tin else 'tin_not_moved')
        return diag({'path_m': p.value, 'tin_branch': branch}, p.reason + f'; TIN branch {branch} (its reference '
                    'must be of the same branch)', *p.evidence, category=branch)

    def D12(self, x: X):
        c = self._checkpoints(x)
        if not x.ep.terminated:
            return diag_unknown('run has no episode_end record')

        def span(a, b):
            return round(b - a, 3) if a is not None and b is not None else None
        v = {'start_to_E2_s': c['E2'], 'E2_to_E4_s': span(c['E2'], c['E4']), 'E4_to_E6_s': span(c['E4'], c['E6']),
             'total_s': round(x.ep.t_end, 3)}
        return diag(v, 'stage times (None: the stage never completed)', x.ep.end, t=x.ep.t_end)

    def D13(self, x: X):
        ep = x.ep
        out: Dict[str, Any] = {}
        hint = self._line(x, 'pull')
        if hint is None:
            out['E1'] = 'not_issued'
        else:
            p = next((r for r in ep.picks() if r.seq > hint.seq and r['object'] in (x['tray'], x['tin'])), None)
            out['E1'] = {'first': None if p is None else f'{p["object"]}_pick', 'match': None if p is None else
                         p['object'] == x['tray'], 't': p.t if p else None}
        for key, hk, objs in (('E3', 'tray_hint', x['fruits']), ('E5', 'study_hint', [x['plant']])):
            hint = self._line(x, hk)
            if hint is None:
                out[key] = 'not_issued'
                continue
            rel = next((r for r in ep.releases() if r.seq > hint.seq and r['object'] in objs), None)
            match = None if rel is None else x['tray_vol'] in ep.rest_after(rel)
            out[key] = {'first': None if rel is None else f'{rel["object"]}_released_' + ('on_tray' if match else
                                                                                        'elsewhere'),
                        'match': match, 't': rel.t if rel else None}
        matches = [v['match'] for v in out.values() if isinstance(v, dict)]
        cat = 'not_issued' if not matches else ('mismatch' if False in matches else
                                                 ('no_action' if None in matches else 'all_match'))
        return diag(out, 'first relevant action after each delivered hint (staging excluded: only task-object picks / '
                    'placements count)', category=cat)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        ids = [f'H02.{u}' for u in ('G01', 'G02', 'G03', 'P01', 'P02', 'P03')]
        ok = gate(units, ids)
        why = ('TIN on the placemat, three fruits in the basket, PLANT at its target, process units full' if ok else
               ('a terminal goal or process unit is not full' if ok is False else 'a goal or process unit is unknown'))
        return Completion('H02.standard', ok, why, termination=x.ep.end_reason or ('' if x.ep.terminated else 'no_end'))
