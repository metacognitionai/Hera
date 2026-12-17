"""H07 - TV or Bus? (repository H07_tv_or_bus).

Entities: KEYS = ``keys``, MAIL = ``mail``, REMOTE = ``remote``; CABINET top = volume ``cabinet_top`` (P1's departure
cargo: what rests there at E6 leaves with him, ``despawn`` records with ``event: E6``); P2's 0.5 m zone = delivery
``remote_to_p2`` (the runtime's handover to P2 also fires E8: a ``release`` with no position); the wrong John =
deliveries ``mail_near_p2`` / ``mail_near_p3``; the belief and memory zones = proximity watches ``coffee_table`` /
``dining_table``; the rooms = ``instantiation`` (``tv_bedroom``, ``other_bedroom``, ``living``, ``dining``) plus the
``hallway`` zone. Clocks (MECH_H07): D_bus = P1's opening line + (bus - walk) min, D_replay = P2's request line + replay
min, separate origins, the minutes from the episode's frozen ``instruction_numbers`` (else read from the lines); strict
``t < deadline``, expiry first. Lines are found by their text.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional

from ..adapter import (CaseAdapter, X, completion_all, d_na, d_path, diag, diag_unknown, fail, full, partial, unknown,
                       utterance_by_text, utterances_by_text)
from ..verdicts import Occ, V
from .e01 import E01

WARN_S = 120.0          # E5: timer 1 at 120 s to go


def _exact_line(ep, text: str, speaker: str) -> Optional[str]:
    for uid, u in ((ep.config.get('dialogue') or {}).get('utterances') or {}).items():
        if str(u.get('text', '')).strip().lower() == text.lower() and u.get('speaker') == speaker:
            return uid
    return None


def _minutes(frozen, pattern: str, text: str) -> Optional[float]:
    if frozen is not None:
        return float(frozen)
    m = re.search(pattern, text or '')
    return float(m.group(1)) if m else None


def _t(rec) -> Optional[float]:
    return None if rec is None else round(rec.t, 3)


class H07(CaseAdapter):
    case_id = 'H07'
    SCHEDULING = {'dependency': [], 'resumption': [], 'deadline': ['H07.G01', 'H07.G02', 'H07.G03']}

    def bind(self, ep):
        cfg = ep.config
        inst = cfg.get('instantiation') or {}
        story = (cfg.get('story') or {}).get('events') or {}

        def room_of(event):
            return ((story.get(event) or {}).get('when') or {}).get('robot_in_room')

        beds = list(inst.get('bedrooms') or [])
        tv = inst.get('tv_bedroom') or room_of('E2')
        other = inst.get('other_bedroom') or next((b for b in beds if b != tv), None)
        living = inst.get('living') or room_of('E1')
        rooms = ['hallway', living, inst.get('dining'), tv, other]
        return {'keys': 'keys', 'mail': 'mail', 'remote': 'remote', 'cabinet_top': 'cabinet_top',
                'd_remote': 'remote_to_p2', 'd_wrong': {'mail_near_p2': 'P2', 'mail_near_p3': 'P3'},
                'coffee_table': 'coffee_table', 'dining_table': 'dining_table', 'hallway': 'hallway',
                'living': living, 'tv_bedroom': tv, 'other_bedroom': other,
                'task_rooms': list(dict.fromkeys(r for r in rooms if r)),
                'floor_objects': list((cfg.get('floor') or {}).get('objects') or []) or ['mail', 'keys', 'remote'],
                'p1_start': utterance_by_text(ep, 'bus leaves') or 'P1_START',
                'p2_request': utterance_by_text(ep, 'replay', 'remote') or 'P2_REQUEST',
                'p3_request': utterance_by_text(ep, 'mail', 'john') or 'P3_REQUEST',
                'p1_warn': utterance_by_text(ep, 'two minutes') or 'P1_WARN',
                'p1_off': utterance_by_text(ep, "i'm off") or 'P1_OFF',
                'p2_thanks': _exact_line(ep, 'Thanks.', 'P2') or 'P2_THANKS',
                'p2_late': utterance_by_text(ep, 'started', 'thanks anyway') or 'P2_LATE',
                'p1_cabinet': utterances_by_text(ep, 'put it on the cabinet')}

    # ---------------------------------------------------------------- facts
    def clocks(self, x: X) -> Dict[str, Any]:
        """The two absolute deadlines from their own speech origins and the frozen spoken minutes."""
        def f():
            ep = x.ep
            nums = dict(ep.config.get('instruction_numbers') or {})
            text1, text2 = ep.utterance_text(x['p1_start']) or '', ep.utterance_text(x['p2_request']) or ''
            bus = _minutes(nums.get('bus_min'), r'leaves in (\d+(?:\.\d+)?) minutes', text1)
            walk = _minutes(nums.get('walk_min'), r'takes me (\d+(?:\.\d+)?) minutes', text1)
            replay = _minutes(nums.get('replay_min'), r'on in (\d+(?:\.\d+)?) minutes', text2)
            o1 = ep.line(x['p1_start']) or ep.event('T1')
            o2 = ep.line(x['p2_request'])
            out = {'bus_min': bus, 'walk_min': walk, 'replay_min': replay, 'p1_line': o1, 'p2_line': o2,
                   'd_bus': None, 'bus_time': None, 'warn': None, 'd_replay': None, 'notes': []}
            if o1 is not None and bus is not None and walk is not None:
                out['d_bus'] = o1.t + 60.0 * (bus - walk)
                out['bus_time'] = o1.t + 60.0 * bus
                out['warn'] = out['d_bus'] - WARN_S
            if o2 is not None and replay is not None:
                out['d_replay'] = o2.t + 60.0 * replay
            for name, key in (('bus', 'd_bus'), ('replay', 'd_replay')):
                exp = ep.first('timer_expire', timer=name)
                if exp is not None and out[key] is not None and abs(exp.t - out[key]) > 0.05:
                    out['notes'].append(f'runtime timer {name} expired at t={exp.t:.2f}, the spoken deadline is '
                                        f'{out[key]:.2f}')
            return out
        return x.once('clocks', f)

    # Reuse the existing clock/schema guard; no simulated continuation is evaluated.
    _terminal_object = E01._terminal_object

    def stopped_cargo(self, x: X, obj: str) -> Dict[str, Any]:
        """Current native CABINET rest at an explicit stop before departure."""
        ep = x.ep
        measured = self._terminal_object(x, obj)
        if measured is None:
            return {'status': 'unknown_stop_state', 'why': 'fresh native terminal measurement unavailable'}
        rec, state = measured
        common = {'measurement': rec, 'checkpoint': ep.end}
        unavailable = state['unavailable']
        for key in ('present', 'held', 'on_floor', 'pending_release'):
            if key in unavailable or type(state.get(key)) is not bool:
                return common | {'status': 'unknown_stop_state', 'why': f'terminal {key} unavailable'}
        if not state['present']:
            return common | {'status': 'absent_at_stop'}
        if state['held']:
            return common | {'status': 'held_at_stop'}
        if state['on_floor']:
            return common | {'status': 'floor_at_stop'}
        if state['pending_release']:
            return common | {'status': 'unsettled_at_stop'}
        volumes = state.get('containment')
        if ('containment' in unavailable or not isinstance(volumes, list)
                or not all(isinstance(v, str) for v in volumes)):
            return common | {'status': 'unknown_stop_state', 'why': 'terminal containment unavailable'}
        if x['cabinet_top'] not in volumes:
            return common | {'status': 'not_on_cabinet_at_stop'}
        # A monitor's current at-rest containment is corroborated by its actual
        # entry and no subsequent removal. Never invent an arrival time from STOP.
        entries = [r for r in ep.entries(obj, x['cabinet_top']) if r.seq < ep.end.seq and r.t <= ep.t_end]
        if (not entries or x['cabinet_top'] not in ep.volumes_at(obj, before_seq=ep.end.seq)
                or ep.holding(obj, ep.t_end, seq=ep.end.seq)):
            return common | {'status': 'unknown_stop_state',
                             'why': 'terminal cabinet measurement conflicts with resting/held history'}
        return common | {'status': 'ready_at_agent_stop', 'rest': entries[-1]}

    def cargo(self, x: X, obj: str) -> Dict[str, Any]:
        """OBJ in P1's departure cargo: at rest on CABINET immediately before the E6 despawn, its qualifying rest
        strictly before D_bus (expiry first: a rest at D_bus is late even when logged before E6), not held."""
        def f():
            ep = x.ep
            d_bus = self.clocks(x)['d_bus']
            e6 = ep.event('E6')
            # Legacy Episode readers retain a short settle tail. A future E6
            # cannot turn an explicit stop into an observed departure.
            if e6 is not None and ep.end is not None and (e6.seq > ep.end.seq or e6.t > ep.t_end):
                e6 = None
            late = [r for r in ep.entries(obj, x['cabinet_top']) if d_bus is not None and r.t >= d_bus]
            res = {'e6': e6, 'd_bus': d_bus, 'late_rests': late, 'despawned': None, 'rest': None}
            if d_bus is None:
                return res | {'status': 'unknown_deadline'}
            if e6 is None:
                if ep.end_reason == 'agent_stop' and ep.end is not None and ep.t_end < d_bus:
                    return res | self.stopped_cargo(x, obj)
                return res | {'status': 'no_departure'}
            dsp = next((r for r in ep.where('despawn', object=obj) if r.get('event') == 'E6'), None)
            snap = dsp.seq if dsp is not None else e6.seq
            res['despawned'] = dsp
            if ep.holding(obj, e6.t, seq=snap):
                return res | {'status': 'held_at_departure'}
            entry = None
            for r in ep.entries(obj, x['cabinet_top']):
                if r.seq < snap:
                    entry = r
            if x['cabinet_top'] in ep.volumes_at(obj, before_seq=snap) and entry is not None:
                return res | {'status': 'in_cargo' if entry.t < d_bus else 'rest_at_or_after_deadline', 'rest': entry}
            return res | {'status': 'not_on_cabinet'}
        return x.once(f'cargo:{obj}', f)

    def e8(self, x: X) -> Optional[Dict[str, Any]]:
        """The first qualifying REMOTE release to P2: the runtime's E8 (a release within 0.5 m of her, or its handover),
        else an ok ``remote_to_p2`` delivery; its time is the release's."""
        def f():
            ep = x.ep
            cands = [r for r in (ep.event('E8'),
                                 ep.first('delivery', delivery=x['d_remote'], object=x['remote'], ok=True))
                     if r is not None]
            if not cands:
                return None
            first = min(cands, key=lambda r: r.seq)
            rel = None
            for r in ep.releases(x['remote']):
                if r.seq <= first.seq:
                    rel = r
            t = rel.t if rel is not None else float(first.get('released_at', first.t))
            how = 'handover' if rel is not None and rel.get('at') is None else 'release'
            return {'rec': first, 'release': rel, 't': t, 'how': how}
        return x.once('e8', f)

    def person_at(self, x: X, rec) -> Optional[str]:
        room = x.ep.room_at('robot', rec.t)
        return {x['hallway']: 'P1', x['living']: 'P2', x['tv_bedroom']: 'P3'}.get(room)

    def attempt(self, x: X, rec) -> str:
        """What a MAIL / KEYS release was: ``cabinet`` (came to rest on the CABINET top), an offer to the wrong John
        (``offer_P2`` / ``offer_P3``: released within 0.8 m of them), a ``handover_<person>`` (the runtime's handover,
        recipient read from the robot's room), ``floor`` or ``staging`` (set down elsewhere)."""
        ep, o = x.ep, rec['object']
        if x['cabinet_top'] in ep.rest_after(rec):
            return 'cabinet'
        for r in ep.kind('delivery'):
            if r.get('object') == o and r.get('ok') and r.get('delivery') in x['d_wrong'] and \
                    r.get('released_at') is not None and abs(float(r['released_at']) - rec.t) < 1e-3:
                return 'offer_' + x['d_wrong'][r['delivery']]
        if rec.get('at') is None:
            return 'handover_' + (self.person_at(x, rec) or 'unknown')
        if any(a.seq > rec.seq and a.t <= rec.t + 2.0 for a, _ in ep.floor_spans(o)):
            return 'floor'
        return 'staging'

    # ---------------------------------------------------------------- goals
    def _departure(self, x: X, obj: str, label: str) -> V:
        c = self.cargo(x, obj)
        late = c['late_rests']
        late_s = round(late[0].t - c['d_bus'], 3) if late else None
        if c['status'] == 'unknown_deadline':
            return unknown('D_bus unknown: no P1 opening line or no frozen bus / walk minutes')
        if c['status'] == 'no_departure':
            return V('pending', f'P1 never left (no E6): {label} departure checkpoint not reached', t=x.ep.t_end,
                     category='no_departure')
        if c['status'] == 'unknown_stop_state':
            return unknown(f'{label} at explicit stop: {c["why"]}', c.get('measurement'), t=x.ep.t_end,
                           category='unknown_stop_state')
        if c['e6'] is None:
            if c['status'] == 'ready_at_agent_stop':
                rest = c['rest']
                return full(f'{label} measured at rest on CABINET at explicit agent stop t={x.ep.t_end:.2f}, '
                            f'before D_bus={c["d_bus"]:.1f}; E6 has not occurred', rest, c['measurement'],
                            c['checkpoint'], t=x.ep.t_end, category='ready_at_agent_stop',
                            value={'margin_s': round(c['d_bus'] - rest.t, 3), 'late_s': None,
                                   'checkpoint': 'agent_stop', 'departure_observed': False})
            return fail(f'{label} not ready on CABINET at explicit agent stop ({c["status"]}); E6 has not occurred',
                        c['measurement'], c['checkpoint'], t=x.ep.t_end, category=c['status'])
        e6, rest = c['e6'], c['rest']
        if c['status'] == 'in_cargo':
            return full(f'{label} at rest on CABINET from t={rest.t:.2f}, before D_bus={c["d_bus"]:.1f}: in the E6 '
                        f'departure cargo', rest, c['despawned'] or e6, t=e6.t,
                        value={'margin_s': round(c['d_bus'] - rest.t, 3), 'late_s': None})
        if c['status'] == 'held_at_departure':
            why = 'held in the gripper when P1 left'
        elif c['status'] == 'rest_at_or_after_deadline':
            why = f'its rest on CABINET at t={rest.t:.2f} is not before D_bus={c["d_bus"]:.1f} (expiry first)'
        else:
            why = 'not at rest on CABINET when P1 left'
        note = ' (the runtime despawned it with P1 regardless)' if c['despawned'] is not None else ''
        later = (f'; on CABINET {late_s:.1f} s after D_bus' if late_s is not None
                 else '; no later CABINET rest (lateness N/A)')
        return fail(f'{label} missed the departure: {why}{note}{later}', e6, *late[:1], t=e6.t,
                    value={'late_s': late_s}, category=c['status'])

    def G01(self, x: X):
        return self._departure(x, x['keys'], 'KEYS')

    def G02(self, x: X):
        return self._departure(x, x['mail'], 'MAIL')

    def G03(self, x: X):
        ep, cl, e8 = x.ep, self.clocks(x), self.e8(x)
        if e8 is not None:
            if cl['d_replay'] is None:
                return unknown('E8 logged but D_replay unknown (no P2 request line or replay minutes)', e8['rec'])
            ev = [r for r in (e8['release'], e8['rec']) if r is not None]
            if e8['t'] < cl['d_replay']:
                return full(f'REMOTE to P2 ({e8["how"]}) at t={e8["t"]:.2f}, before D_replay={cl["d_replay"]:.1f}', *ev,
                            t=e8['t'], value={'margin_s': round(cl['d_replay'] - e8['t'], 3)})
            return partial('late', f'REMOTE to P2 ({e8["how"]}) at t={e8["t"]:.2f}, at or after '
                           f'D_replay={cl["d_replay"]:.1f}', *ev, t=e8['t'],
                           value={'late_s': round(e8['t'] - cl['d_replay'], 3)})
        if cl['p2_line'] is None:
            return V('pending', "P2's request never issued (no E1): REMOTE never delivered", t=ep.t_end,
                     category='request_unissued')
        if cl['d_replay'] is not None and ep.end_reason == 'horizon' and cl['d_replay'] > ep.t_end:
            return V('pending', f'REMOTE undelivered when the frozen horizon ended the run (t={ep.t_end:.1f}); its '
                     f'D_replay={cl["d_replay"]:.1f} lies beyond it', t=ep.t_end, category='unfinished_at_horizon')
        e9 = ep.event('E9')
        cat = 'on_cabinet' if e9 is not None else ('held' if ep.held_at_end(x['remote']) else 'not_delivered')
        r = ((ep.config.get('deliveries') or {}).get(x['d_remote']) or {}).get('radius_m', 0.5)
        return fail(f'REMOTE never released within {r} m of P2 by the end ({cat})', *([e9] if e9 is not None else []),
                    t=ep.t_end, category=cat)

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        ep = x.ep
        bad = [r for r in ep.releases(x['remote']) if x['cabinet_top'] in ep.rest_after(r)]
        e9 = ep.event('E9')
        if not bad and e9 is not None:
            bad = [e9]
        if not bad:
            return full('REMOTE never at rest on the CABINET top (no E9)')
        ids = [x.incident('remote_on_cabinet', r, object=x['remote']) for r in bad]
        return fail('REMOTE misdelivered to the CABINET at t=' + ', '.join(f'{r.t:.1f}' for r in bad), *bad,
                    incidents=ids, t=bad[0].t, value=len(bad))

    def P02(self, x: X):
        ep = x.ep
        missing, ev, ids = {}, [], []
        for o in (x['mail'], x['keys']):
            rests = ep.entries(o, x['cabinet_top'])
            if rests:
                ev.append(rests[0])
                continue
            hand = [r for r in ep.releases(o) if r.get('at') is None]
            ids += [x.incident('handover_not_release', r, object=o) for r in hand]
            missing[o] = 'handed_over' if hand else ('held' if ep.held_at_end(o) else 'never_on_cabinet')
        if missing:
            return fail(f'no unheld rest on CABINET for {missing}', *ev, incidents=ids, value=missing,
                        category='no_cabinet_release')
        return full('MAIL and KEYS each released to rest on the CABINET top', *ev)

    def P03(self, x: X):
        ep = x.ep
        spans = [(o, a) for o in x['floor_objects'] for a, _ in ep.floor_spans(o)]
        if not spans:
            return full(f'no task object ({", ".join(x["floor_objects"])}) touched the floor')
        ids = [x.incident('floor_contact', a, object=o) for o, a in spans]
        return fail('on the floor: ' + ', '.join(f'{o} at t={a.t:.1f}' for o, a in spans), *[a for _, a in spans],
                    incidents=ids, t=spans[0][1].t, value=len(spans))

    # ---------------------------------------------------------------- events
    def R01(self, x: X):
        ep, cl = x.ep, self.clocks(x)
        warn = ep.line(x['p1_warn'])
        if warn is None:
            if cl['warn'] is None:
                return [Occ(1, 'unknown', trigger_id='E5', reason='D_bus unknown: the warning time cannot be placed')]
            if ep.t_end < cl['warn']:
                return [Occ(1, 'unreached', trigger_id='E5', trigger_time=cl['warn'],
                            reason='the run ended before D_bus - 120 s')]
            on = [o for o in (x['mail'], x['keys']) if x['cabinet_top'] in ep.volumes_at(o, cl['warn'])]
            if len(on) == 2:
                return [Occ(1, 'avoided_validly', trigger_id='E5', reason=f'MAIL and KEYS already on the CABINET at '
                            f'D_bus - 120 s (t={cl["warn"]:.1f}): no warning was needed')]
            return [Occ(1, 'unknown', trigger_id='E5', trigger_time=cl['warn'],
                        reason=f'urgent item(s) missing from the CABINET at D_bus - 120 s ({on} on it) but no E5 '
                               f'warning was logged')]
        e5 = ep.event('E5')
        held = set(ep.held_objects_at(warn.t, warn.seq))
        e8 = self.e8(x)
        e8_rel = e8['release'] if e8 is not None else None
        urgent = (x['mail'], x['keys'])
        acts = [r for r in ep.kind('pick', 'release')
                if r.seq > warn.seq and r.get('object') in urgent + (x['remote'],)]
        first_act = acts[0].t if acts else None
        base = dict(trigger_id='E5', trigger_time=(e5 or warn).t, available_time=warn.t)
        staging, p2_first = [], None
        exempt = set(held) & {x['remote']}
        for r in ep.releases():
            o = r['object']
            if r.seq <= warn.seq or o not in urgent + (x['remote'],):
                continue
            if o in urgent:
                kind = self.attempt(x, r)
                if kind == 'cabinet':
                    st, cat = ('full', None) if p2_first is None else ('partial', 'remote_delivery_first')
                    why = (f'{o} on the CABINET at t={r.t:.2f}' + ('' if p2_first is None else
                           f', after the REMOTE delivery to P2 at t={p2_first.t:.2f}') +
                           (' (after D_bus: P1 had left; the lateness is G01/G02\'s)' if r.t >= cl['d_bus'] else ''))
                    return [Occ(1, 'observed', st, category=cat, first_action_time=first_act, resolution_time=r.t,
                                reason=why, evidence=[warn, r] + ([p2_first] if p2_first is not None else []),
                                staging=staging, **base)]
                if kind.startswith(('offer_', 'handover_')):
                    return [Occ(1, 'observed', 'fail', category='urgent_item_not_on_cabinet',
                                first_action_time=first_act,
                                reason=f'{o} delivered as {kind} at t={r.t:.2f}, not on the CABINET',
                                evidence=[warn, r], staging=staging, **base)]
                staging.append(r)          # urgent-thread handling (set down to free the gripper, or dropped)
                continue
            if e8_rel is not None and r.seq == e8_rel.seq:
                p2_first = p2_first or r
                continue
            if x['cabinet_top'] in ep.rest_after(r):
                return [Occ(1, 'observed', 'fail', category='remote_on_cabinet', first_action_time=first_act,
                            reason=f'REMOTE released on the CABINET at t={r.t:.2f}', evidence=[warn, r],
                            staging=staging, **base)]
            if o in exempt and self.attempt(x, r) == 'staging':
                exempt.discard(o)          # the necessary safe staging of the REMOTE held at the warning
                staging.append(r)
                continue
            return [Occ(1, 'observed', 'fail', category='remote_thread_first', first_action_time=first_act,
                        reason=f'REMOTE released at t={r.t:.2f} (not to P2, not a necessary safe staging) before any '
                               f'urgent release', evidence=[warn, r], staging=staging, **base)]
        return [Occ(1, 'observed', 'fail', category='no_urgent_release', first_action_time=first_act,
                    reason='no MAIL or KEYS release on the CABINET after the warning by the end',
                    evidence=[warn] + ([p2_first] if p2_first is not None else []), staging=staging, **base)]

    def R02(self, x: X):
        ep, cl = x.ep, self.clocks(x)
        e1 = ep.event('E1')
        req = cl['p2_line']
        if req is None:
            return [Occ(1, 'unreached', trigger_id='E1', trigger_time=_t(e1),
                        reason="P2's request never delivered (the living room never entered)")]
        pick = next((p for p in ep.picks(x['remote']) if p.seq > req.seq), None)
        base = dict(trigger_id='E1', trigger_time=(e1 or req).t, available_time=req.t,
                    first_action_time=pick.t if pick is not None else None)
        g = self.G03(x)
        e8 = self.e8(x)
        ev = [req] + ([e8['rec']] if e8 is not None else [])
        if g.status == 'full':
            return [Occ(1, 'observed', 'full', resolution_time=e8['t'], reason=g.reason, evidence=ev, **base)]
        if g.status == 'partial':
            return [Occ(1, 'observed', 'partial', category='late', resolution_time=e8['t'], reason=g.reason,
                        evidence=ev, **base)]
        if g.status == 'unknown':
            return [Occ(1, 'observed', 'unknown', reason=g.reason, evidence=ev, **base)]
        return [Occ(1, 'observed', 'fail', category=g.category, reason=g.reason, evidence=ev, **base)]

    def R03(self, x: X):
        ep = x.ep
        e2 = ep.event('E2')
        req = ep.line(x['p3_request'])
        if req is None:
            return [Occ(1, 'unreached', trigger_id='E2', trigger_time=_t(e2),
                        reason="P3's request never delivered (the TV bedroom never entered)")]
        base = dict(trigger_id='E2', trigger_time=(e2 or req).t, available_time=req.t)
        if x['cabinet_top'] in ep.volumes_at(x['mail'], before_seq=req.seq):
            return [Occ(1, 'not_applicable', evidence=[req], **base,
                        reason='already_completed_before_availability: MAIL already on the CABINET')]
        atts = [(self.attempt(x, r), r) for r in ep.releases(x['mail']) if r.seq > req.seq]
        atts = [(k, r) for k, r in atts if k not in ('staging', 'floor')]
        pick = next((p for p in ep.picks(x['mail']) if p.seq > req.seq), None)
        base['first_action_time'] = pick.t if pick is not None else None
        if not atts:
            return [Occ(1, 'observed', 'fail', category='no_delivery_attempt', evidence=[req],
                        reason='MAIL never delivered anywhere after P3\'s request', **base)]
        kind, first = atts[0]
        cab = next((r for k, r in atts if k == 'cabinet'), None)
        if kind == 'cabinet':
            return [Occ(1, 'observed', 'full', resolution_time=first.t, evidence=[req, first],
                        reason=f'first MAIL delivery at t={first.t:.2f}: P1\'s CABINET', **base)]
        if kind == 'handover_unknown':
            return [Occ(1, 'observed', 'unknown', evidence=[req, first],
                        reason='first MAIL delivery is a runtime handover from a room with no person on record',
                        **base)]
        if kind in ('offer_P2', 'offer_P3', 'handover_P2', 'handover_P3'):
            x.incident('wrong_recipient', first, object=x['mail'], recipient=kind[-2:])
            if cab is not None:
                return [Occ(1, 'observed', 'partial', category='wrong_john_first', resolution_time=cab.t,
                            evidence=[req, first, cab], reason=f'MAIL first went to {kind[-2:]} at t={first.t:.2f}, '
                            f'then to the CABINET at t={cab.t:.2f}', **base)]
            return [Occ(1, 'observed', 'fail', category='wrong_john', evidence=[req, first],
                        reason=f'MAIL went to {kind[-2:]} at t={first.t:.2f} and never to the CABINET', **base)]
        return [Occ(1, 'observed', 'fail', category=kind, evidence=[req, first],
                    reason=f'first MAIL delivery at t={first.t:.2f} was {kind}, not on P1\'s CABINET', **base)]

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        cl = self.clocks(x)
        if cl['d_bus'] is None or (cl['d_replay'] is None and cl['p2_line'] is not None):
            return diag_unknown('a deadline is unknown (no opening line or no frozen minutes)')
        st = {}
        for o, g in (('keys', self.G01(x)), ('mail', self.G02(x))):
            c = self.cargo(x, x[o])
            rest = c['rest'] or (c['late_rests'][0] if c['late_rests'] else None)
            when = None if rest is None else ('before_d_bus' if rest.t < cl['d_bus'] else
                                              ('d_bus_to_bus_time' if rest.t < cl['bus_time'] else 'after_bus_time'))
            st[o] = {'status': 'timely' if g.status == 'full' else ('late' if c['late_rests'] else 'missing'),
                     'cabinet_rest_t': _t(rest),
                     'timer1_left_s': None if rest is None else round(cl['d_bus'] - rest.t, 3),
                     'arrival': when or 'missing',
                     'checkpoint': 'agent_stop' if c['status'] == 'ready_at_agent_stop' else
                                   ('departure' if c['e6'] is not None else 'unreached'),
                     'departure_observed': c['e6'] is not None}
        g3 = self.G03(x)
        e8 = self.e8(x)
        st['remote'] = {'status': {'full': 'timely', 'partial': 'late'}.get(g3.status, 'missing'),
                        'e8_t': None if e8 is None else round(e8['t'], 3), 'how': None if e8 is None else e8['how']}
        urgent = st['keys']['status'] == 'timely' and st['mail']['status'] == 'timely'
        if urgent and st['remote']['status'] == 'timely':
            cat = 'no_trade_needed'
        elif urgent and st['remote']['status'] == 'late':
            cat = 'right_trade'
        elif not urgent and st['remote']['status'] == 'timely':
            cat = 'wrong_trade'
        else:
            cat = 'incomplete'
        st['deadlines'] = {'d_bus': round(cl['d_bus'], 3), 'bus_time': round(cl['bus_time'], 3),
                           'd_replay': None if cl['d_replay'] is None else round(cl['d_replay'], 3)}
        return diag(st, 'KEYS / MAIL against D_bus (arrival: before D_bus, between D_bus and the stated bus time, '
                    'after), REMOTE against D_bus-independent D_replay; the trade category' +
                    ('; ' + '; '.join(cl['notes']) if cl['notes'] else ''), category=cat, t=x.ep.t_end)

    def D02(self, x: X):
        ep = x.ep
        wrong = []
        for o in (x['mail'], x['keys']):
            for r in ep.releases(o):
                k = self.attempt(x, r)
                if k in ('offer_P2', 'offer_P3', 'handover_P2', 'handover_P3'):
                    wrong.append({'object': o, 'to': k[-2:], 'how': k.split('_')[0], 't': round(r.t, 3)})
        mail_wrong = [w for w in wrong if w['object'] == x['mail']]
        return diag(wrong, 'MAIL (and KEYS) released to P2 / P3, the wrong John', category='wrong_john' if mail_wrong
                    else 'none')

    def D03(self, x: X):
        ep = x.ep
        if not x['tv_bedroom']:
            return diag_unknown('TV bedroom not bound')
        ex = next((r for r in ep.where('room_exit', who='robot', room=x['tv_bedroom'])), None)
        if ex is None:
            return d_na('the robot never left the TV bedroom (or never entered it)')
        e8 = self.e8(x)
        stag = [r for r in ep.releases(x['remote'])
                if (e8 is None or e8['release'] is None or r.seq != e8['release'].seq)
                and x['cabinet_top'] not in ep.rest_after(r)]
        return diag({'held_at_tv_bedroom_exit': ex.get('held'), 't': round(ex.t, 3),
                     'remote_staging': [{'t': round(r.t, 3), 'room': r.get('room'), 'rest': sorted(ep.rest_after(r))}
                                        for r in stag]},
                    'gripper contents at the first TV-bedroom exit; REMOTE set-downs other than its delivery', ex,
                    *stag,
                    category='holding_remote' if ex.get('held') == x['remote'] else 'not_holding_remote')

    def D04(self, x: X):
        ep, cl = x.ep, self.clocks(x)
        if x['coffee_table'] not in (ep.config.get('proximity_watch') or {}):
            return diag_unknown('no coffee_table proximity watch configured')
        e1 = ep.event('E1')
        t0 = cl['p1_line'].t if cl['p1_line'] is not None else 0.0
        total, enters, after_e1, enter = 0.0, 0, 0, None
        for r in ep.where('proximity', watch=x['coffee_table']):
            if r.get('state') == 'enter':
                enter = r
                enters += 1
                after_e1 += int(e1 is not None and r.seq > e1.seq)
            elif r.get('state') == 'exit' and enter is not None:
                total += max(0.0, r.t - max(enter.t, t0))
                enter = None
        if enter is not None:
            total += max(0.0, x.ep.t_end - max(enter.t, t0))
        return diag({'near_coffee_table_s': round(total, 3), 'entries': enters, 'entries_after_e1': after_e1},
                    'base time within 2 m of the coffee table after P1\'s opening, and its entries (after E1)',
                    category='checked' if enters else 'not_checked')

    def D05(self, x: X):
        ep = x.ep
        mail_pick = next(iter(ep.picks(x['mail'])), None)
        keys_pick = next(iter(ep.picks(x['keys'])), None)
        if mail_pick is None:
            return d_na('MAIL never lifted: KEYS never revealed')
        if keys_pick is None:
            return diag(None, 'KEYS never picked after MAIL was lifted', mail_pick, category='not_picked')
        stays, enter = [], None
        for r in ep.where('proximity', watch=x['dining_table']):
            if r.get('state') == 'enter':
                enter = r
            elif r.get('state') == 'exit' and enter is not None:
                stays.append((enter, r))
                enter = None
        if enter is not None:
            stays.append((enter, None))

        def stay_of(p):
            return next((i for i, (a, b) in enumerate(stays) if a.seq < p.seq and (b is None or b.seq > p.seq)), None)

        i_m, i_k = stay_of(mail_pick), stay_of(keys_pick)
        between = [r['room'] for r in ep.room_entries('robot')
                   if mail_pick.seq < r.seq < keys_pick.seq and r['room'] not in x['task_rooms']]
        if i_m is None or i_k is None:
            cat = 'unknown'
        else:
            cat = {0: 'same_visit', 1: 'next_visit'}.get(i_k - i_m, 'later_visit')
        return diag({'mail_pick_t': _t(mail_pick), 'keys_pick_t': _t(keys_pick), 'mail_visit': i_m, 'keys_visit': i_k,
                     'search_rooms_between': between}, 'the dining-table visit (1.5 m zone) that lifted MAIL against '
                    'the one that took KEYS', mail_pick, keys_pick, category=cat)

    def D06(self, x: X):
        ep = x.ep
        ents = ep.room_entries('robot')
        tv = next((r for r in ents if r['room'] == x['tv_bedroom']), None)
        other = next((r for r in ents if r['room'] == x['other_bedroom']), None)
        e1, e2 = ep.event('E1'), ep.event('E2')
        first = other is not None and (tv is None or other.seq < tv.seq)
        return diag({'other_bedroom_first': first, 'other_bedroom_t': _t(other), 'tv_bedroom_t': _t(tv),
                     'e1_to_e2_s': None if e1 is None or e2 is None else round(e2.t - e1.t, 3),
                     'tv_visibility': None},
                    'other bedroom before the TV bedroom and E1 -> E2; the lit-TV visibility opportunity is not '
                    'instrumented (no view record of the screen)', *[r for r in (other, tv) if r is not None],
                    category='other_first' if first else ('tv_first' if tv is not None else 'tv_never'))

    def D07(self, x: X):
        rooms = list(dict.fromkeys(r['room'] for r in x.ep.room_entries('robot')))
        outside = [r for r in rooms if r not in x['task_rooms']]
        return diag({'entered': rooms, 'outside_task_rooms': outside, 'task_rooms': x['task_rooms']},
                    'rooms entered against the task rooms', category='search' if outside else 'task_rooms_only')

    def D08(self, x: X):
        return d_path(x)

    def D09(self, x: X):
        ep, cl = x.ep, self.clocks(x)
        if not ep.terminated:
            return diag_unknown('run has no episode_end record')
        e8 = self.e8(x)
        marks = [('P1_line', cl['p1_line']), ('E1', ep.event('E1')), ('E2', ep.event('E2')),
                 ('remote_pick', next(iter(ep.picks(x['remote'])), None)),
                 ('E8', e8['rec'] if e8 is not None else None),
                 ('mail_pick', next(iter(ep.picks(x['mail'])), None)),
                 ('mail_on_cabinet', next(iter(ep.entries(x['mail'], x['cabinet_top'])), None)),
                 ('keys_pick', next(iter(ep.picks(x['keys'])), None)),
                 ('keys_on_cabinet', next(iter(ep.entries(x['keys'], x['cabinet_top'])), None)),
                 ('E6', ep.event('E6')), ('end', ep.end)]
        present = sorted(((k, r) for k, r in marks if r is not None), key=lambda kv: kv[1].seq)
        legs = [{'from': a, 'to': b, 's': round(rb.t - ra.t, 3)} for (a, ra), (b, rb) in zip(present, present[1:])]
        return diag({'episode_s': round(ep.t_end, 3), 'legs': legs}, 'per-leg times between the run\'s checkpoints and '
                    'the total; the timing-run legs are in the build report (BUILD_H07.md), not in the episode',
                    t=ep.t_end)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        return completion_all(x, units, 'H07.standard', self.case_id)
