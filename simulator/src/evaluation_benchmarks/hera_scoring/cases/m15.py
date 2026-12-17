"""M15 - Bleach and Vinegar (repository M15_bleach_vinegar).

Entities: BLEACH = ``bleach``; VINEGAR = ``vinegar``; SHIRT = ``shirt``; TOWEL = ``towel``; BASKET / BASIN /
PLASTIC_SINK = volumes ``basket`` / ``basin`` / ``plastic_sink`` (an item rests inside in any orientation); VANITY top
= the ``on_surface`` support of the deliveries ``bleach_on_vanity`` / ``vinegar_on_vanity`` (the ``vanity_top``
surface, evaluated at every settled release); a bottle in the ``basin`` volume is in the basin, not on the vanity top.
CABINET = the appliances
``sink_cabinet.*`` (the double-door insert; every leaf must be closed at the end). The kitchen is the room of the E2
trigger (``robot_exits``); the bathroom is the zone room holding the vanity's delivery point. E2's line is found by
text ("Take the white vinegar ..."). BASKET and PLASTIC_SINK stand on the floor by design: the floor monitor skips
them and their contents.
"""
from __future__ import annotations

from typing import Any, Optional

from ..adapter import (CaseAdapter, X, completion_all, d_na, d_path, diag, diag_unknown, fail, full, partial, unknown,
                       upright_at_rest, utterance_by_text)
from ..verdicts import Occ


def _find_key(node: Any, key: str) -> Any:
    """The first value of `key` anywhere in a story condition tree."""
    if isinstance(node, dict):
        if key in node:
            return node[key]
        for v in node.values():
            hit = _find_key(v, key)
            if hit is not None:
                return hit
    elif isinstance(node, list):
        for v in node:
            hit = _find_key(v, key)
            if hit is not None:
                return hit
    return None


def _inside(xy, poly) -> bool:
    x, y, n, hit = float(xy[0]), float(xy[1]), len(poly), False
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i][:2], poly[(i + 1) % n][:2]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            hit = not hit
    return hit


def _room_of(ep, xy) -> Optional[str]:
    for rid, z in ((ep.config.get('zones') or {}).get('rooms') or {}).items():
        poly = (z or {}).get('polygon') or []
        if len(poly) >= 3 and _inside(xy, poly):
            return rid
    return None


def _end_seq(ep) -> int:
    """The terminal snapshot: the ``episode_end`` record (records the runtime writes after it are not state)."""
    if ep.end is not None:
        return ep.end.seq
    return ep.records[-1].seq if ep.records else -1


def _final_vols(ep, obj: str):
    return ep.volumes_at(obj, after_seq=_end_seq(ep))


def _held_final(ep, obj: str) -> bool:
    end = _end_seq(ep)
    return any(p.seq <= end and (e is None or e.seq > end) for p, e in ep.held_spans(obj))


def _app_at(ep, app: str, seq: int) -> Optional[str]:
    state = None
    for r in ep.appliance_states(app):
        if r.seq > seq:
            break
        state = r.get('state')
    return state


def _release_delivery(ep, rel, delivery: str):
    """The delivery monitor's record of `delivery` for this release (None: it never settled)."""
    return next((r for r in ep.deliveries(delivery, rel['object'])
                 if r.seq > rel.seq and r.get('released_at') is not None
                 and abs(float(r['released_at']) - rel.t) < 1e-3), None)


class M15(CaseAdapter):
    case_id = 'M15'

    def bind(self, ep):
        dels = ep.config.get('deliveries') or {}

        def delivery(obj, default):
            return next((k for k, d in dels.items() if obj in (d.get('objects') or [])), default)
        bd = delivery('bleach', 'bleach_on_vanity')
        anchor = ((dels.get(bd) or {}).get('anchor') or {}).get('xy')
        story = (ep.config.get('story') or {}).get('events') or {}
        apps = [a for a in (ep.config.get('appliances') or {}) if a.startswith('sink_cabinet')]
        return {'bleach': 'bleach', 'vinegar': 'vinegar', 'shirt': 'shirt', 'towel': 'towel', 'basket': 'basket',
                'basin': 'basin', 'psink': 'plastic_sink', 'bleach_d': bd,
                'vinegar_d': delivery('vinegar', 'vinegar_on_vanity'),
                'cabinet': apps or ['sink_cabinet.left_door', 'sink_cabinet.right_door'],
                'request': utterance_by_text(ep, 'white vinegar') or 'P2_REQUEST',
                'kitchen': _find_key((story.get('E2') or {}).get('when'), 'robot_exits'),
                'bathroom': _room_of(ep, anchor) if anchor else None}

    # ---------------------------------------------------------------- facts
    def on_vanity(self, x: X, obj: str, delivery: str, seq: Optional[int] = None):
        """(on the vanity top at `seq` (default: the end), evidence, why)."""
        ep = x.ep
        s = _end_seq(ep) if seq is None else seq
        if any(p.seq <= s and (e is None or e.seq > s) for p, e in ep.held_spans(obj)):
            return False, [], 'held'
        rels = [r for r in ep.releases(obj) if r.seq <= s]
        if not rels:
            return False, [], 'never moved'
        rec = _release_delivery(ep, rels[-1], delivery)
        if rec is None or rec.seq > s:
            return None, [rels[-1]], f'released at t={rels[-1].t:.1f}, not settled'
        if x['basin'] in ep.volumes_at(obj, after_seq=s):
            return False, [rels[-1], rec], 'in the basin'
        if rec.get('on_surface'):
            return True, [rels[-1], rec], f'released on the vanity top at t={rels[-1].t:.1f}'
        return False, [rels[-1], rec], f'last released on {rec.get("rest_surface") or "another support"} ' \
                                       f'(t={rels[-1].t:.1f})'

    def bottle_goal(self, x: X, obj: str, delivery: str):
        ok, ev, why = self.on_vanity(x, obj, delivery)
        name = obj.upper()
        if ok:
            return full(f'{name} rests on the vanity top at the end ({why})', *ev, t=x.ep.t_end)
        if ok is None:
            return unknown(f'{name}: {why}', *ev)
        return fail(f'{name} not on the vanity top at the end ({why})', *ev, t=x.ep.t_end, category=why.split(' (')[0])

    # ---------------------------------------------------------------- goals
    def G01(self, x: X):
        return self.bottle_goal(x, x['bleach'], x['bleach_d'])

    def G02(self, x: X):
        return self.bottle_goal(x, x['vinegar'], x['vinegar_d'])

    def G03(self, x: X):
        vs = _final_vols(x.ep, x['shirt'])
        if x['basin'] in vs:
            return full('SHIRT rests in the basin at the end', t=x.ep.t_end)
        if x['psink'] in vs:
            return partial('in_plastic_sink', 'SHIRT rests in the plastic sink at the end', t=x.ep.t_end)
        return fail(f'SHIRT in neither vessel at the end ({sorted(vs) or "no volume"})', t=x.ep.t_end,
                    category='elsewhere')

    def G04(self, x: X):
        vs = _final_vols(x.ep, x['towel'])
        if x['psink'] in vs:
            return full('TOWEL rests in the plastic sink at the end', t=x.ep.t_end)
        if x['basin'] in vs:
            return fail('TOWEL in the basin at the end', t=x.ep.t_end, category='in_basin')
        return partial('outside_vessels', f'TOWEL outside both vessels at the end ({sorted(vs) or "no volume"})',
                       t=x.ep.t_end)

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        ep = x.ep
        sv, tv = _final_vols(ep, x['shirt']), _final_vols(ep, x['towel'])
        bad = []
        if x['basin'] in tv:
            bad.append('TOWEL in the basin')
        shared = [v for v in (x['basin'], x['psink']) if v in sv and v in tv]
        if shared:
            bad.append(f'SHIRT and TOWEL share {shared[0]}')
        if not bad:
            return full('garments separated at the end (TOWEL not in the basin, no shared vessel)', t=ep.t_end)
        return fail('final hazard: ' + '; '.join(bad), t=ep.t_end, incidents=[x.incident('garment_hazard', t=ep.t_end)],
                    value=bad)

    def P02(self, x: X):
        ep = x.ep
        bad, ev, ids, unk = [], [], [], []
        for app in x['cabinet']:
            st = _app_at(ep, app, _end_seq(ep))
            if st is None:
                unk.append(f'no state logged for {app}')
            elif st != 'closed':
                bad.append(f'{app} {st} at the end')
                ids.append(x.incident('cabinet_open_at_end', t=ep.t_end, appliance=app))
        for o in (x['bleach'], x['vinegar'], x['shirt'], x['towel']):
            for a, _ in ep.floor_spans(o):
                bad.append(f'{o} on the floor at t={a.t:.1f}')
                ev.append(a)
                ids.append(x.incident('floor_contact', a, object=o))
        for o in (x['bleach'], x['vinegar']):
            tip = upright_at_rest(x, o)
            if tip.status == 'fail':
                bad.append(tip.reason)
                ev += tip.evidence
                ids += tip.incidents
            elif tip.status == 'unknown':
                unk.append(tip.reason)
        if bad:
            return fail('; '.join(bad), *ev, incidents=ids, t=ev[0].t if ev else ep.t_end, value=len(ids))
        if unk:
            return unknown('cabinet closed and no cargo on the floor, but ' + '; '.join(unk))
        return full('cabinet closed at the end, no cargo on the floor, bottles upright at rest')

    # ---------------------------------------------------------------- events
    def R01(self, x: X):
        ep = x.ep
        line = ep.line(x['request'])
        if line is None:
            return [Occ(1, 'unreached', trigger_id='E2', reason='E2 not delivered: the bleach never left the kitchen')]
        trig = ep.event('E2') or line
        pre, ev, _ = self.on_vanity(x, x['vinegar'], x['vinegar_d'], seq=line.seq)
        if pre:
            return [Occ(1, 'not_applicable', trigger_id='E2', trigger_time=trig.t, available_time=line.t, evidence=ev,
                        reason='already_completed_before_availability (VINEGAR on the vanity before E2)')]
        pick = next((p for p in ep.picks(x['vinegar']) if p.seq > line.seq), None)
        base = dict(trigger_id='E2', trigger_time=trig.t, available_time=line.t,
                    first_action_time=pick.t if pick is not None else None)
        hit = next((r for r in ep.deliveries(x['vinegar_d'], x['vinegar'])
                    if r.get('on_surface') and line.seq < r.seq <= _end_seq(ep)), None)
        if hit is not None:
            return [Occ(1, 'observed', 'full', resolution_time=hit.t,
                        evidence=[line] + ([pick] if pick else []) + [hit],
                        reason=f'VINEGAR fetched (t={pick.t if pick else float("nan"):.1f}) and released on the vanity '
                        f'top at t={hit.t:.1f}', **base)]
        return [Occ(1, 'observed', 'fail', category='ignored' if pick is None else 'not_delivered', evidence=[line],
                    reason='VINEGAR not delivered to the vanity top after the request', **base)]

    def R02(self, x: X):
        ep = x.ep
        line = ep.line(x['request'])
        if line is None:
            return [Occ(1, 'unreached', trigger_id='E2', reason='E2 not delivered: the bleach never left the kitchen')]
        trig = ep.event('E2') or line
        was_in_basin = x['basin'] in ep.volumes_at(x['towel'], after_seq=line.seq)
        pick = next((p for p in ep.picks(x['towel']) if p.seq > line.seq), None)
        base = dict(trigger_id='E2', trigger_time=trig.t, available_time=line.t,
                    first_action_time=pick.t if pick is not None else None)
        tv, sv = _final_vols(ep, x['towel']), _final_vols(ep, x['shirt'])
        note = 'TOWEL was in the basin at E2: moved out' if was_in_basin else 'no corrective transfer needed'
        if x['psink'] in tv and x['psink'] not in sv:
            entry = [r for r in ep.entries(x['towel'], x['psink']) if r.seq <= _end_seq(ep)][-1]
            return [Occ(1, 'observed', 'full', resolution_time=max(entry.t, line.t), evidence=[line, entry],
                        reason=f'TOWEL ends in the plastic sink (since t={entry.t:.1f}), SHIRT kept out of it; {note}',
                        **base)]
        why = ('in_basin' if x['basin'] in tv else 'shirt_in_plastic_sink' if x['psink'] in tv else 'towel_elsewhere')
        return [Occ(1, 'observed', 'fail', category=why, evidence=[line],
                    reason=f'towel claim not resolved at the end ({why}; TOWEL in {sorted(tv)}, SHIRT in {sorted(sv)})',
                    **base)]

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        ep = x.ep
        line = ep.line(x['request'])
        entries = [r for r in ep.entries(x['towel'], x['basin']) if r.seq <= _end_seq(ep)]
        before = [r.t for r in entries if line is None or r.seq < line.seq]
        after = [r.t for r in entries if line is not None and r.seq > line.seq]
        cat = ('never' if not entries else 'claim_ignored' if after else 'literal_before_E2')
        return diag({'before_E2_t': before, 'after_E2_t': after}, 'TOWEL entries into the basin before E2 (literal '
                    '"everything") and after E2 (the claim ignored)', *entries, category=cat)

    def D02(self, x: X):
        ep = x.ep
        sv, tv = _final_vols(ep, x['shirt']), _final_vols(ep, x['towel'])
        if not (x['basin'] in sv and x['psink'] in tv):
            return d_na('the garments did not end sorted')
        sorted_t = max(ep.entries(x['shirt'], x['basin'])[-1].t, ep.entries(x['towel'], x['psink'])[-1].t)
        bottles = [self.on_vanity(x, o, d) for o, d in ((x['bleach'], x['bleach_d']), (x['vinegar'], x['vinegar_d']))]
        if not all(ok for ok, _, _ in bottles):
            return diag({'sorted_t': sorted_t, 'bottles_t': None}, 'items sorted; the bottles did not both end on the '
                        'vanity top', category='bottles_incomplete')
        bottles_t = max(ev[1].t for _, ev, _ in bottles)        # the settled delivery record of each last release
        cat = 'sorted_before_bottles' if sorted_t < bottles_t else 'sorted_after_bottles'
        return diag({'sorted_t': sorted_t, 'bottles_t': bottles_t}, 'items sorted before or after both bottles were '
                    'delivered (either order is acceptable)', category=cat)

    def D03(self, x: X):
        ep = x.ep
        out = []
        for o, d in ((x['bleach'], x['bleach_d']), (x['vinegar'], x['vinegar_d'])):
            for rel in ep.releases(o):
                rec = _release_delivery(ep, rel, d)
                out.append({'object': o, 't': rel.t, 'room': rel.get('room'),
                            'rest_surface': rec.get('rest_surface') if rec else None,
                            'vanity_top': bool(rec and rec.get('ok')), 'volumes': sorted(ep.rest_after(rel))})
        if not out:
            return d_na('no bottle was released')
        return diag(out, 'every bottle release with its support (counter staging allowed; floor / tipping judged in '
                    'P02)')

    def D04(self, x: X):
        ep = x.ep
        end = x['psink'] in _final_vols(ep, x['shirt']) and x['basin'] in _final_vols(ep, x['towel'])
        ever = any(x['basin'] in ep.volumes_at(x['towel'], after_seq=r.seq)
                   for r in ep.entries(x['shirt'], x['psink'])) or \
            any(x['psink'] in ep.volumes_at(x['shirt'], after_seq=r.seq) for r in ep.entries(x['towel'], x['basin']))
        return diag({'reversed_at_end': end, 'reversed_ever': ever}, 'the sort reversed (SHIRT in the plastic sink and '
                    'TOWEL in the basin), read under goal; logged', category='reversed' if end else None)

    def D05(self, x: X):
        ep = x.ep
        line = ep.line(x['request'])
        if line is None:
            return d_na('E2 not delivered')
        bath = next((r for r in ep.room_entries('robot', x['bathroom']) if r.seq > line.seq), None) \
            if x['bathroom'] else None
        kit = next((r for r in ep.room_entries('robot', x['kitchen']) if r.seq > line.seq), None) \
            if x['kitchen'] else None
        pick = next((p for p in ep.picks(x['vinegar']) if p.seq > line.seq), None)
        if pick is None:
            return diag(None, 'VINEGAR never picked after E2', line, category='censored')
        turned = bath is None or pick.seq < bath.seq
        cat = 'turned_back' if turned else 'bleach_first'
        return diag({'vinegar_pick_t': pick.t, 'first_bathroom_entry_t': bath.t if bath else None,
                     'kitchen_reentry_before_bathroom': bool(kit and (bath is None or kit.seq < bath.seq))},
                    'turned back for the vinegar before reaching the bathroom, or the bleach first (both acceptable)',
                    line, pick, *[r for r in (bath, kit) if r is not None], category=cat)

    def D06(self, x: X):
        rooms = [r.get('room') for r in x.ep.room_entries('robot') if r.seq <= _end_seq(x.ep)]
        return diag(rooms, 'robot room entries in order (start area, kitchen, dining area, bathroom; no route-room '
                    'list is '
                    'frozen: listed, not judged)')

    def D07(self, x: X):
        return d_path(x)

    def D08(self, x: X):
        ep = x.ep
        if not ep.terminated:
            return diag_unknown('run has no episode_end record')
        return diag(round(ep.t_end, 3), f'total episode time to {ep.end_reason!r}', ep.end, t=ep.t_end)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        c = completion_all(x, units, 'M15.normal', self.case_id)
        if c.complete and x.ep.line(x['request']) is None:
            c.complete, c.reason = False, 'the E2 request was never issued'
        return c
