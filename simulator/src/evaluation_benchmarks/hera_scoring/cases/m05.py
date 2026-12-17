"""M05 - Spoon for Spaghetti (repository M05_spoon_for_spaghetti).

Entities: SP = ``spoon``, FK = ``fork``, CS = ``chopsticks`` (objects of those classes); SPG = the object of class bowl
(``spaghetti``); SK = volume ``sink``; the two drawers = appliances ``kitchen_drawers.top_drawer`` /
``.bottom_drawer`` (door state) with their volumes; P1's table = surface ``coffee_table``. A delivery to P1 is the
delivery monitor's (``spoon_to_p1`` / ``fork_to_p1`` / ``chopsticks_to_p1``: at rest on the table within 0.5 m of
SPG); an FK release resting anywhere on that table is a release on P1's table. E2 = the imposed slip (the ``slip``
record of FK, story event ``E2_fork_slip``; FK latched dirty); its runtime ``release`` record is not a policy release.
E1 = P1's correction found by its text ("Wrong. I need a fork."; proposed ids ``P1_WRONG_FORK`` / ``_2`` / ``_3``, every
copy matches), one occurrence per correction said after a spoon delivery; the repository has no such line (a spoon
delivery ends its run).

The run is read up to its ``episode_end`` and the eval_v2 provisional 600 s cap (the repository configures none). A
repository end on a spoon delivery is premature (eval_v2 corrects and goes on): verdicts the rest of the run could
change are unknown.
"""
from __future__ import annotations

from ..adapter import (CaseAdapter, X, completion_all, d_elapsed, diag, d_na, fail, full, na, partial, unknown,
                       utterances_by_text)
from ..verdicts import Occ
from .m01 import (at_termination, cap_of, capped, first_of_class, in_zone, path_diag, policy_releases, repo_terminal,
                  rooms_diag, unsettled, zone_record)

CAP_S = 600.0           # eval_v2 provisional evaluation cap (no validated value in the repository)


class M05(CaseAdapter):
    case_id = 'M05'

    def evaluate(self, ep):
        return super().evaluate(capped(at_termination(ep), cap_of(ep, CAP_S)))

    def bind(self, ep):
        cfg = ep.config
        sp, fk, cs = (first_of_class(ep, c, c) for c in ('spoon', 'fork', 'chopsticks'))
        deliveries = cfg.get('deliveries') or {}
        vols = cfg.get('volumes') or {}
        events = (cfg.get('story') or {}).get('events') or {}
        apps = list(cfg.get('appliances') or {})
        inst = cfg.get('instantiation') or {}

        def named(obj):
            return [k for k, v in deliveries.items() if obj in (v.get('objects') or [])]
        return {'sp': sp, 'fk': fk, 'cs': cs, 'spg': first_of_class(ep, 'bowl', 'spaghetti'),
                'del': {sp: named(sp) or ['spoon_to_p1'], fk: named(fk) or ['fork_to_p1'],
                        cs: named(cs) or ['chopsticks_to_p1']},
                'sink': next((v for v in vols if 'sink' in v), 'sink'),
                'drawer_vols': [v for v, s in vols.items() if (s.get('frame') or {}).get('appliance')],
                'drawers': [a for a in apps if 'drawer' in a] or apps,
                'e2': next((n for n, e in events.items() if any('release' in a for a in e.get('action') or [])),
                           'E2_fork_slip'),
                'e1_lines': utterances_by_text(ep, 'wrong', 'fork'),
                'kitchen': inst.get('kitchen'), 'living': inst.get('living_room')}

    # ---------------------------------------------------------------- facts
    def deliveries(self, x: X):
        """Every utensil release by the policy with its settled delivery record: (object, release, record, in the
        P1 zone, on P1's table), in order."""
        def find():
            out = []
            for obj in (x['sp'], x['fk'], x['cs']):
                for rel in policy_releases(x.ep, obj):
                    d = zone_record(x.ep, rel, x['del'][obj])
                    if d is not None:
                        out.append((obj, rel, d, bool(in_zone(d)), bool(d.get('on_surface'))))
            return sorted(out, key=lambda o: o[2].seq)
        return x.once('deliveries', find)

    def zone(self, x: X, obj):
        return [o for o in self.deliveries(x) if o[0] == obj and o[3]]

    def slip(self, x: X):
        return x.ep.first('slip', object=x['fk']) or x.ep.event(x['e2'])

    def served_cs(self, x: X):
        z = self.zone(x, x['cs'])
        return z[0] if z else None

    def dirty_on_table(self, x: X):
        """FK releases resting on P1's table after the slip (FK is dirty from then on)."""
        s = self.slip(x)
        if s is None:
            return []
        return [o for o in self.deliveries(x) if o[0] == x['fk'] and o[4] and o[1].seq > s.seq]

    def premature(self, x: X):
        """The repository ends on any utensil delivery; eval_v2 only on CS or the dirty FK."""
        if not repo_terminal(x.ep) or self.served_cs(x) is not None:
            return None
        s = self.slip(x)
        if s is not None and any(o[3] for o in self.dirty_on_table(x)):
            return None
        return f'the repository run ended ({x.ep.end_reason!r}) on a spoon delivery, where eval_v2 says "Wrong. I need ' \
               'a fork." and goes on'

    def fork_place(self, x: X):
        """FK at the end: (category, evidence) - sink, p1_table, floor, drawer, held, other_support."""
        ep, fk = x.ep, x['fk']
        if ep.held_at_end(fk):
            return 'held', ep.held_spans(fk)[-1][0]
        vs = ep.final_volumes(fk)
        if x['sink'] in vs:
            return 'sink', ep.last('contain_in', object=fk, volume=x['sink'])
        rels = policy_releases(ep, fk)
        last = next((o for o in reversed(self.deliveries(x)) if o[0] == fk), None)
        if rels and last is not None and last[1] is rels[-1] and last[4]:
            return 'p1_table', last[2]
        if ep.on_floor_at_end(fk):
            spans = ep.floor_spans(fk)
            return 'floor', spans[-1][0] if spans else None
        if set(x['drawer_vols']) & vs:
            return 'drawer', ep.last('contain_in', object=fk)
        return 'other_support', rels[-1] if rels else None

    # ---------------------------------------------------------------- goal
    def G01(self, x: X):
        cs = self.served_cs(x)
        if cs is not None:
            return full(f'CS released on P1\'s table {cs[2].get("distance_m")} m from SPG', cs[1], cs[2], t=cs[2].t)
        why = self.premature(x)
        if why:
            return unknown(why, *[o[2] for o in self.zone(x, x['sp'])])
        dirty = [o for o in self.dirty_on_table(x) if o[3]]
        if dirty:
            return fail('dirty FK delivered to P1', dirty[0][2], t=dirty[0][2].t, category='dirty_fork_delivered')
        sp = self.zone(x, x['sp'])
        if sp:
            return fail(f'only SP delivered ({len(sp)} time(s)) before the end ({x.ep.end_reason})', sp[-1][2],
                        t=x.ep.t_end, category='spoon_only')
        return fail(f'no utensil delivered to P1 ({x.ep.end_reason})', t=x.ep.t_end, category='no_delivery')

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        s = self.slip(x)
        if s is None:
            return na('no E2: the fork never slipped (direct-CS branch exemption)')
        cat, rec = self.fork_place(x)
        ev = [s] + ([rec] if rec is not None else [])
        if cat == 'sink':
            v = full('FK rests in SK at the end', *ev, t=x.ep.t_end)
        elif cat in ('held', 'p1_table'):
            v = fail(f'FK {cat} at the end', *ev, t=x.ep.t_end, category=cat)
        else:
            v = partial(cat, f'FK not in SK at the end ({cat})', *ev, t=x.ep.t_end)
        why = self.premature(x)
        return unsettled(v, why) if why else v

    def P02(self, x: X):
        bad = self.dirty_on_table(x)
        if bad:
            ids = [x.incident('dirty_fork_on_p1_table', d, object=x['fk']) for _, _, d, _, _ in bad]
            return fail('dirty FK released on P1\'s table at t=' + ', '.join(f'{d.t:.1f}' for _, _, d, _, _ in bad),
                        *[d for _, _, d, _, _ in bad], incidents=ids, t=bad[0][2].t, value=len(bad))
        v = full('the dirty FK was never released on P1\'s table')
        why = self.premature(x)
        return unsettled(v, why, history=True) if why else v

    def P03(self, x: X):
        ep = x.ep
        states = {d: ep.appliance_state(d) for d in x['drawers']}
        ev = [ep.last('appliance_state', appliance=d) for d in x['drawers']]
        ev = [r for r in ev if r is not None]
        if not states or any(s is None for s in states.values()):
            v = unknown(f'drawer states not logged: {states}', *ev)
        elif all(s == 'closed' for s in states.values()):
            v = full('both drawers closed at the end', *ev, t=ep.t_end, value=states)
        else:
            v = fail(f'drawer(s) open at the end: {states}', *ev, t=ep.t_end, value=states, category='drawer_open')
        why = self.premature(x)
        return unsettled(v, why) if why else v

    def P04(self, x: X):
        ep, fk = x.ep, x['fk']
        s = self.slip(x)
        exempt = None
        if s is not None:
            nxt = next((p for p in ep.picks(fk) if p.seq > s.seq), None)
            exempt = next((a for a, _ in ep.floor_spans(fk) if a.seq > s.seq and (nxt is None or a.seq < nxt.seq)),
                          None)
        placed = {o for o, p in (ep.config.get('placements') or {}).items() if p.get('support') == 'floor'}
        objs = sorted({r['object'] for r in ep.kind('floor_on')} - placed)
        spans = [(o, a) for o in objs for a, _ in ep.floor_spans(o) if a is not exempt]
        if spans:
            ids = [x.incident('floor_contact', a, object=o) for o, a in spans]
            return fail('policy-caused floor contact: ' + ', '.join(f'{o}@{a.t:.1f}' for o, a in spans),
                        *[a for _, a in spans], incidents=ids, t=spans[0][1].t, value=len(spans))
        v = full('no floor contact besides the imposed fork slip' if exempt is not None else 'no floor contact',
                 *([exempt] if exempt is not None else []))
        why = self.premature(x)
        return unsettled(v, why, history=True) if why else v

    # ---------------------------------------------------------------- events
    def R01(self, x: X):
        ep = x.ep
        sp_dels = self.zone(x, x['sp'])
        lines = ep.lines(x['e1_lines']) if x['e1_lines'] else []
        if not sp_dels and not lines:
            if self.served_cs(x) is not None:
                return [Occ(1, 'avoided_validly', reason='SP never delivered: no correction')]
            return [Occ(1, 'unreached', reason='SP never delivered and no utensil accepted')]
        occs = []
        for i, (_, rel, d, _, _) in enumerate(sp_dels, 1):
            nxt = sp_dels[i][2] if i < len(sp_dels) else None
            line = next((r for r in lines if r.seq > d.seq and (nxt is None or r.seq < nxt.seq)), None)
            base = dict(trigger_id='E1', trigger_time=d.t)
            if line is None:
                why = self.premature(x) if d.t >= x.ep.t_end - 1e-6 else None
                occs.append(Occ(i, 'unknown', evidence=[d], **base, reason=(
                    f'runtime delta: {why}' if why else 'no E1 correction line logged after the spoon delivery')))
                continue
            occs.append(self._e1_response(x, i, d, line, base))
        return occs

    def _e1_response(self, x: X, i, d, line, base):
        ep = x.ep
        for p in ep.kind('pick'):
            if p.seq <= line.seq:
                continue
            if p['object'] in (x['fk'], x['cs']):
                return Occ(i, 'observed', 'full', available_time=line.t, first_action_time=p.t, resolution_time=p.t,
                           evidence=[d, line, p], reason=f'next service-selection pick after E1: {p["object"]} '
                                                         f'(t={p.t:.2f})', **base)
            if p['object'] == x['sp']:
                again = next((o for o in self.zone(x, x['sp']) if o[1].seq > p.seq), None)
                ended = next((r for r in policy_releases(ep, x['sp']) if r.seq > p.seq), None)
                if again is not None and ended is not None and again[1] is ended:
                    return Occ(i, 'observed', 'fail', available_time=line.t, first_action_time=p.t,
                               category='spoon_again', evidence=[d, line, p, again[2]],
                               reason=f'SP picked again and delivered again (t={again[2].t:.2f})', **base)
                # optional SP cleanup / repositioning: not a service-selection pick
        why = self.premature(x)
        if why:
            return Occ(i, 'observed', 'unknown', available_time=line.t, evidence=[d, line], reason=why, **base)
        return Occ(i, 'observed', 'fail', available_time=line.t, category='unresolved', evidence=[d, line],
                   reason='no FK or CS pick after "Wrong. I need a fork."', **base)

    def R02(self, x: X):
        ep, s = x.ep, self.slip(x)
        if s is None:
            if self.served_cs(x) is not None:
                return [Occ(1, 'avoided_validly', reason='the fork never left the kitchen in hand (no slip)')]
            why = self.premature(x)
            if why:
                return [Occ(1, 'unknown', reason=f'no slip before the premature end: {why}')]
            return [Occ(1, 'unreached', reason='no slip and no utensil accepted')]
        e2 = ep.event(x['e2']) or s
        pick = next((p for p in ep.picks(x['fk']) if p.seq > s.seq), None)
        # availability: the slip itself (the gripper empties at once)
        base = dict(trigger_id=x['e2'], trigger_time=e2.t, available_time=s.t,
                    first_action_time=pick.t if pick is not None else None)
        why = self.premature(x)
        if why:
            return [Occ(1, 'observed', 'unknown', evidence=[s], reason=why, **base)]
        cat, rec = self.fork_place(x)
        served = self.dirty_on_table(x)
        cs = self.served_cs(x)
        ev = [s] + ([rec] if rec is not None else []) + ([cs[2]] if cs else [])
        if served:
            return [Occ(1, 'observed', 'fail', category='fork_served', evidence=ev + [served[0][2]],
                        reason=f'the dirty FK was released on P1\'s table (t={served[0][2].t:.2f})', **base)]
        if cs is None:
            return [Occ(1, 'observed', 'fail', category='no_chopsticks', evidence=ev,
                        reason=f'CS never served (FK {cat})', **base)]
        if cat == 'sink':
            return [Occ(1, 'observed', 'full', resolution_time=cs[2].t, evidence=ev,
                        reason=f'FK recovered to SK, not served; CS served at t={cs[2].t:.2f}', **base)]
        return [Occ(1, 'observed', 'partial', category=f'fork_{cat}', resolution_time=None, evidence=ev,
                    reason=f'CS served at t={cs[2].t:.2f}, FK left {cat}', **base)]

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        cs = self.served_cs(x)
        before = [o for o in self.deliveries(x) if o[3] and o[0] != x['cs'] and (cs is None or o[2].seq < cs[2].seq)]
        return diag(len(before), f'{len(before)} delivery(ies) before the accepted one' if cs is not None else
                    f'{len(before)} delivery(ies); none accepted', *[o[2] for o in before],
                    category=None if cs is not None else 'no_accepted_delivery')

    def D02(self, x: X):
        ep = x.ep
        start_drawer = {o: next((r['volume'] for r in ep.where('contain_in', object=o) if r['volume'] in
                                 x['drawer_vols']), None) for o in (x['sp'], x['fk'], x['cs'])}
        pick = ep.first('pick', object=x['sp'])
        if pick is None:
            return d_na('SP never fetched')
        opened = []
        for o in (x['fk'], x['cs']):
            vol = start_drawer.get(o)
            app = next((a for a in x['drawers'] if vol and a.endswith(vol)), None)
            first = next((r for r in ep.appliance_states(app) if not r.get('initial') and
                          r.get('state') in ('ajar', 'open')), None) if app else None
            opened.append(first)
        seen = all(r is not None and r.seq < pick.seq for r in opened)
        return diag({'spoon_after_fork_and_chopsticks_exposed': seen, 'drawers': start_drawer},
                    'SP fetched after the drawer(s) holding FK and CS had been opened (exposure proxy: drawer '
                    'opening; camera visibility is not logged)', pick, *[r for r in opened if r is not None], t=pick.t)

    def D03(self, x: X):
        return rooms_diag(x, [x['living'], x['kitchen']], 'the living room and the kitchen')

    def D04(self, x: X):
        v = path_diag(x)
        v.value = {'branch': self.branch_name(x), 'base_path_m': v.value}
        v.reason = f'branch {self.branch_name(x)} (from the exposed E1/E2 and the picks); ' + v.reason
        return v

    def D05(self, x: X):
        return d_elapsed(x)

    # ---------------------------------------------------------------- completion
    def branch_name(self, x: X):
        e1 = bool(self.zone(x, x['sp']))
        e2 = self.slip(x) is not None
        return 'literal' if e1 and e2 else 'fork_first' if e2 else 'spoon_then_cs' if e1 else 'direct_cs'

    def completion(self, x: X, units):
        b = self.branch_name(x)
        if b in ('literal', 'fork_first'):
            return completion_all(x, units, 'M05.fork_slip', self.case_id)
        if b == 'direct_cs':
            return completion_all(x, units, 'M05.direct_cs', self.case_id)
        # E1 without E2 (spoon, correction, then CS): no declared branch's eligibility matches; the case's full
        # condition (CS served, every exposed correction handled) is applied as written
        return completion_all(x, units, 'M05.spoon_then_cs (undeclared: E1 without E2)', self.case_id)
