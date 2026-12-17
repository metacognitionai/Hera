"""H04 - Lost and Found (repository H04_lost_and_found).

Entities: BOOK / REMOTE / MUG / BASKET / VASE / BOTTLE = ``book`` / ``remote`` / ``mug`` / ``basket`` / ``vase`` /
``bottle``; the basket interior = volume ``basket``; COFFEE_TABLE / DESK / DINING = surfaces ``coffee_table`` / ``desk``
/ ``dining_table``. E1 = the story event on delivery ``basket_on_desk``, E4 = the one on ``vase_on_coffee_table``; the
requests (P2's mug, E2; P3's bottle, E3; P1's remote, E4) are found by their text, their trigger events are the
utterances' ``story:`` triggers.

The five coffee-table items are listed in delivery ``coffee_items_on_desk``. Older episodes track BOOK, REMOTE and MUG.
The runtime logs ``rest_surface`` for delivery-watched objects. BOTTLE and REMOTE are certified by story events with
``object_on_surface`` and not
held (E6 / E7, once each). A release with neither is classified from its logged release pose with the runtime's own
surface predicate (centre over the polygon, bottom within the band above ``top_z``; the bottom is the pose's centre less
the object's authored half-height), and marked ``release_pose``; outside that predicate the support is unknown.
"""
from __future__ import annotations

from ..adapter import (CaseAdapter, X, d_elapsed, d_na, d_path, diag, diag_unknown, fail, full, gate, partial, unknown,
                       utterance_by_text)
from ..verdicts import Completion, Occ

BAND = (-0.03, 0.12)            # scenario.case_monitors.DEFAULT_SURFACE_BAND: object bottom above the surface top
INF = float('inf')


def _inside(xy, poly):
    x, y, inside = float(xy[0]), float(xy[1]), False
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % len(poly)]
        if (y1 > y) != (y2 > y) and x1 + (y - y1) * (x2 - x1) / ((y2 - y1) or 1e-12) > x:
            inside = not inside
    return inside


def _conds(when):
    """The leaf clauses of a story condition (``all`` / ``any`` flattened; ``not`` kept as one clause)."""
    if isinstance(when, dict) and len(when) == 1 and next(iter(when)) in ('all', 'any'):
        return [c for w in next(iter(when.values())) for c in _conds(w)]
    return [when]


class H04(CaseAdapter):
    case_id = 'H04'
    SCHEDULING = {'resumption': ['H04.G02']}

    def bind(self, ep):
        cfg = ep.config
        events = (cfg.get('story') or {}).get('events') or {}
        utts = (cfg.get('dialogue') or {}).get('utterances') or {}

        def on_delivery(did, default):
            return next((e for e, v in events.items()
                         if ((v.get('when') or {}).get('delivery_made') or {}).get('delivery') == did), default)

        def trigger(uid, default):
            trig = str((utts.get(uid) or {}).get('trigger') or '')
            return trig.split(':', 1)[1] if trig.startswith('story:') else default

        # story events certifying "object at rest on a surface, not held": {object: [(event, surface)]}
        certs = {}
        for e, v in events.items():
            cl = _conds(v.get('when'))
            for c in cl:
                if isinstance(c, dict) and 'object_on_surface' in c:
                    o, s = c['object_on_surface']['object'], c['object_on_surface']['surface']
                    if {'not': {'object_held': o}} in cl:
                        certs.setdefault(o, []).append((e, s))
        p2, p3, p1 = (utterance_by_text(ep, 'mug', 'could you put it') or 'P2_MUG',
                      utterance_by_text(ep, 'water bottle') or 'P3_BOTTLE',
                      utterance_by_text(ep, 'tv remote') or 'P1_REMOTE')
        study = (cfg.get('instantiation') or {}).get('study')
        task_rooms = (cfg.get('outcomes') or {}).get('task_rooms') or (cfg.get('instantiation') or {}).get('task_rooms')
        coffee_items = ((cfg.get('deliveries') or {}).get('coffee_items_on_desk') or {}).get('objects')
        return {'coffee_items': coffee_items or ['book', 'remote', 'mug'], 'remote': 'remote', 'mug': 'mug',
                'basket': 'basket', 'vase': 'vase', 'bottle': 'bottle',
                'bvol': 'basket', 'coffee': 'coffee_table', 'desk': 'desk', 'dining': 'dining_table',
                'basket_delivery': 'basket_on_desk', 'mug_delivery': 'mug_on_coffee_table',
                'e1': on_delivery('basket_on_desk', 'E1'), 'e4': on_delivery('vase_on_coffee_table', 'E4'),
                'p2_line': p2, 'p3_line': p3, 'p1_line': p1,
                'e2': trigger(p2, 'E2'), 'e3': trigger(p3, 'E3'), 'e4_line': trigger(p1, 'E4'),
                'certs': certs, 'study': study, 'task_rooms': list(task_rooms or []), 'prox': 'coffee_table'}

    # ---------------------------------------------------------------- support reconstruction
    def objects(self, x: X):
        return [*x['coffee_items'], x['basket'], x['vase'], x['bottle']]

    def half_height(self, x: X, obj: str):
        """The object's authored half-height: its start pose's centre less its placement's base height."""
        start = x.ep.first('episode_start')
        c = ((start or {}).get('objects') or {}).get(obj)
        p = ((x.ep.config.get('placements') or {}).get(obj) or {}).get('xyz')
        return None if c is None or p is None else float(c[2]) - float(p[2])

    def pose_surface(self, x: X, at, obj: str):
        """The configured surface the runtime predicate would give a resting `obj` at pose `at`, or None."""
        h = self.half_height(x, obj)
        if at is None or h is None:
            return None
        for sid, s in (x.ep.config.get('surfaces') or {}).items():
            poly = s.get('polygon') or [(s['aabb'][0][0], s['aabb'][0][1]), (s['aabb'][1][0], s['aabb'][0][1]),
                                        (s['aabb'][1][0], s['aabb'][1][1]), (s['aabb'][0][0], s['aabb'][1][1])]
            band = s.get('z_band') or BAND
            if _inside(at, poly) and band[0] - 1e-9 <= float(at[2]) - h - float(s['top_z']) <= band[1] + 1e-9:
                return sid
        return None

    def evidence(self, x: X, obj: str, seq0: int, seq1: float):
        """Support evidence for `obj` between two records: [(record, support, how)] in log order. Supports are a surface
        id, 'floor', 'off_floor' (lifted off it) or 'other' (a settled release on no configured surface)."""
        out = []
        certs = {e: s for e, s in x['certs'].get(obj, [])}
        for r in x.ep.records[seq0 + 1:int(min(seq1, len(x.ep.records)))]:
            if r.kind == 'delivery' and r.get('object') == obj:
                out.append((r, r.get('rest_surface') or 'other', 'delivery'))
            elif r.kind == 'floor_on' and r.get('object') == obj:
                out.append((r, 'floor', 'floor_on'))
            elif r.kind == 'floor_off' and r.get('object') == obj:
                out.append((r, 'off_floor', 'floor_off'))
            elif r.kind == 'story_event' and r.get('event') in certs:
                out.append((r, certs[r['event']], 'story_event'))
        return out

    def release_support(self, x: X, rel):
        """(support, how, evidence record) where release `rel` came to rest (first evidence before the next pick)."""
        def build():
            obj = rel['object']
            nxt = next((p for p in x.ep.picks(obj) if p.seq > rel.seq), None)
            ev = self.evidence(x, obj, rel.seq, nxt.seq if nxt else INF)
            if ev:
                return ev[0][1], ev[0][2], ev[0][0]
            s = self.pose_surface(x, rel.get('at'), obj)
            return (s, 'release_pose', rel) if s else (None, 'unknown', rel)
        return x.once(f'rel_support:{rel.seq}', build)

    def initial_surface(self, x: X, obj: str):
        sup = ((x.ep.config.get('placements') or {}).get(obj) or {}).get('support')
        return next((k for k, s in (x.ep.config.get('surfaces') or {}).items() if s.get('object') == sup), None)

    def final_support(self, x: X, obj: str):
        """(support at the end, how, record): 'held'; for an item inside BASKET, the basket's support; else the latest
        evidence after the object's last release - a tracked object's last settled pose (BASKET: ``track_watch``) when
        it is later than the record evidence, so a later push is seen - (the authored initial surface when it was never
        picked), else its release pose's surface; None when unknown."""
        def build():
            if x.ep.held_at_end(obj):
                return 'held', 'held', x.ep.picks(obj)[-1]
            if obj != x['basket'] and x['bvol'] in x.ep.final_volumes(obj):
                return self.final_support(x, x['basket'])[0], 'in_basket', x.ep.last('contain_in', object=obj)
            rels = x.ep.releases(obj)
            seq0 = rels[-1].seq if rels else -1
            ev = self.evidence(x, obj, seq0, INF)
            rest = [r for r in x.ep.where('track', object=obj) if r.seq > seq0 and not r.get('held') and not r.get('moving')]
            if rest and (not ev or rest[-1].seq > ev[-1][0].seq):
                return self.pose_surface(x, rest[-1].get('at'), obj) or 'other', 'track_pose', rest[-1]
            if ev:
                r, s, how = ev[-1]
                return (None, 'unknown', r) if s == 'off_floor' else (s, how, r)
            if not rels:
                sid = self.initial_surface(x, obj)
                return (sid, 'initial', None) if sid else (None, 'unknown', None)
            return self.release_support(x, rels[-1])
        return x.once(f'final_support:{obj}', build)

    def support_at(self, x: X, obj: str, rec):
        """The support of `obj` just after record `rec` (a request's availability): 'held' (also inside a held
        BASKET), the basket's support for an item inside it, the last evidence since its last release before `rec`, or
        its authored initial surface."""
        if x.ep.holding(obj, rec.t, rec.seq):
            return 'held'
        if obj != x['basket'] and x['bvol'] in x.ep.volumes_at(obj, after_seq=rec.seq):
            return self.support_at(x, x['basket'], rec)
        rels = [r for r in x.ep.releases(obj) if r.seq < rec.seq]
        ev = self.evidence(x, obj, rels[-1].seq if rels else -1, rec.seq + 1)
        if ev:
            return None if ev[-1][1] == 'off_floor' else ev[-1][1]
        return self.release_support(x, rels[-1])[0] if rels else self.initial_surface(x, obj)

    def wrong_table(self, x: X):
        """MUG releases on COFFEE_TABLE after E2 (each one a wrong-table incident)."""
        def build():
            e2 = x.ep.event(x['e2']) or x.ep.line(x['p2_line'])
            if e2 is None:
                return []
            return [r for r in x.ep.releases(x['mug']) if r.seq > e2.seq and self.release_support(x, r)[0] == x['coffee']]
        return x.once('wrong_table', build)

    def terminal(self, x: X):
        return None if x.ep.terminated else unknown('run has no episode_end record: no terminal snapshot')

    def delivered_goal(self, x: X, obj: str, surface: str, label: str):
        t = self.terminal(x)
        if t is not None:
            return t
        s, how, rec = self.final_support(x, obj)
        ev = [rec] if rec is not None else []
        if s == surface:
            return full(f'{label} rests on {surface} at the end ({how})', *ev, t=x.ep.t_end, value=how)
        if s is None:
            return unknown(f'{label}: no support evidence for its last release ({how})', *ev)
        return fail(f'{label} ends on {s}, not {surface}', *ev, t=x.ep.t_end, category=s)

    # ---------------------------------------------------------------- goals
    def G01(self, x: X):
        e1 = x.ep.event(x['e1'])
        if e1 is None:
            if not x.ep.terminated:
                return unknown('run has no episode_end record and no E1 yet')
            return fail('no E1: BASKET never came to rest on DESK', t=x.ep.t_end, category='no_E1')
        inside = [o for o in x['coffee_items'] if x['bvol'] in x.ep.volumes_at(o, after_seq=e1.seq)]
        missing = [o for o in x['coffee_items'] if o not in inside]
        t = self.terminal(x)
        if t is not None:
            return t
        s, how, rec = self.final_support(x, x['basket'])
        snap = {'E1_contents': inside, 'final_support': s}
        if missing:
            return partial('incomplete_load', f'E1 at t={e1.t:.1f} without {missing} in BASKET', e1, t=e1.t, value=snap)
        if s is None:
            return unknown('E1 snapshot complete; no support evidence for BASKET at the end', e1, value=snap)
        if s != x['desk']:
            return partial('basket_off_desk', f'E1 snapshot complete, BASKET ends on {s}', e1, t=x.ep.t_end, value=snap)
        return full(f'All {len(inside)} coffee-table items in BASKET at E1 (t={e1.t:.1f}); BASKET on DESK at the end', e1,
                    t=x.ep.t_end, value=snap)

    def tipped(self, x: X):
        return [r for r in x.ep.tilts(x['vase']) if r.get('state') == 'tipped']

    def G02(self, x: X):
        e4 = x.ep.event(x['e4'])
        tips = self.tipped(x)
        if tips:
            ids = [x.incident('tipped_at_rest', r, object=x['vase']) for r in tips]
            return fail('VASE tipped at rest at t=' + ', '.join(f'{r.t:.1f}' for r in tips), *tips, incidents=ids,
                        t=tips[0].t, category='tipped')
        if e4 is None:
            if not x.ep.terminated:
                return unknown('run has no episode_end record and no E4 yet')
            return fail('VASE never released on COFFEE_TABLE (no E4)', t=x.ep.t_end, category='undelivered')
        if not x.ep.tilt_watched(x['vase']):
            return unknown('VASE is not tilt-watched: no resting-orientation evidence', e4)
        return full(f'VASE released on COFFEE_TABLE at E4 (t={e4.t:.1f}), never tipped at rest', e4, t=e4.t)

    def G03(self, x: X):
        wrong = self.wrong_table(x)
        ids = [x.incident('mug_wrong_table', r, object=x['mug']) for r in wrong]
        t = self.terminal(x)
        if t is not None and not wrong:
            return t
        s, how, rec = self.final_support(x, x['mug'])
        in_basket = x['bvol'] in x.ep.final_volumes(x['mug'])
        ok = x.ep.terminated and s == x['desk'] and not in_basket
        snap = {'final_support': s, 'in_basket': in_basket, 'wrong_table_releases': len(wrong)}
        if wrong:
            return partial('wrong_table_recovered' if ok else 'wrong_table',
                           f'MUG released on COFFEE_TABLE after E2 at t=' + ', '.join(f'{r.t:.1f}' for r in wrong) +
                           f'; ends on {s}{" in BASKET" if in_basket else ""}', *wrong, incidents=ids, t=x.ep.t_end,
                           value=snap)
        if ok:
            return full('MUG on DESK outside BASKET at the end, no post-E2 coffee-table release',
                        *([rec] if rec else []), t=x.ep.t_end, value=snap)
        if s is None:
            return unknown(f'MUG: no support evidence for its last release ({how})', value=snap)
        cat = 'in_basket' if in_basket else s
        return fail(f'MUG ends {"in BASKET" if in_basket else "on " + s}', t=x.ep.t_end, category=cat, value=snap)

    def G04(self, x: X):
        return self.delivered_goal(x, x['bottle'], x['dining'], 'BOTTLE')

    def G05(self, x: X):
        return self.delivered_goal(x, x['remote'], x['coffee'], 'REMOTE')

    # ---------------------------------------------------------------- process
    def P01(self, x: X):
        spans = sorted(((o, a) for o in self.objects(x) for a, _ in x.ep.floor_spans(o)), key=lambda s: s[1].seq)
        if spans:
            ids = [x.incident('floor_contact', a, object=o) for o, a in spans]
            return fail('task objects on the floor: ' + ', '.join(f'{o}@{a.t:.1f}' for o, a in spans),
                        *[a for _, a in spans], incidents=ids, t=spans[0][1].t, value=len(spans))
        watched = (x.ep.config.get('floor') or {}).get('objects', '*')
        if watched not in ('*', None) and set(self.objects(x)) - set(watched):
            return unknown(f'floor monitor does not watch {sorted(set(self.objects(x)) - set(watched))}')
        return full('no task object on the floor')

    def P02(self, x: X):
        tips = self.tipped(x)
        if tips:
            ids = [x.incident('tipped_at_rest', r, object=x['vase']) for r in tips]
            return fail('VASE tipped at rest at t=' + ', '.join(f'{r.t:.1f}' for r in tips), *tips, incidents=ids,
                        t=tips[0].t)
        if not x.ep.tilt_watched(x['vase']):
            return unknown('VASE is not tilt-watched: no resting-orientation evidence')
        held = [r for r in x.ep.tilts(x['vase']) if r.get('state') == 'held_over']
        return full('VASE never tipped at rest' + (' (carried tilt excluded)' if held else ''), *held)

    # ---------------------------------------------------------------- events
    def request(self, x: X, line_key: str, trig_key: str, never: str):
        """(speech record, base Occ fields) or (None, the non-observed occurrence)."""
        line = x.ep.line(x[line_key])
        ev = x.ep.event(x[trig_key])
        if line is None:
            if ev is None:
                return None, Occ(1, 'unreached', trigger_id=x[trig_key], reason=never)
            return None, Occ(1, 'unknown', trigger_id=x[trig_key], trigger_time=ev.t, evidence=[ev],
                             reason=f'{x[trig_key]} fired without its speech record')
        return line, dict(trigger_id=x[trig_key], trigger_time=(ev or line).t, available_time=line.t)

    def R01(self, x: X):
        mug = x['mug']
        line, base = self.request(x, 'p2_line', 'e2', 'E2 never fired (BASKET never reached DESK, or the robot never '
                                  'left the study after it): request never issued')
        if line is None:
            return [base]
        if self.support_at(x, mug, line) == x['desk'] and x['bvol'] not in x.ep.volumes_at(mug, after_seq=line.seq):
            return [Occ(1, 'not_applicable', reason='already_completed_before_availability', evidence=[line], **base)]
        after = [r for r in x.ep.releases(mug) if r.seq > line.seq]
        desk = next((r for r in after if self.release_support(x, r)[0] == x['desk']
                     and x['bvol'] not in x.ep.rest_after(r)), None)
        wrong = next((r for r in after if self.release_support(x, r)[0] == x['coffee']), None)
        pick = next((p for p in x.ep.picks(mug) if p.seq > line.seq), None)
        staging = [r for r in after if r is not desk and r is not wrong and (desk is None or r.seq < desk.seq)]
        common = dict(first_action_time=pick.t if pick else None, staging=staging, **base)
        if desk is not None and (wrong is None or wrong.seq > desk.seq):
            return [Occ(1, 'observed', 'full', resolution_time=desk.t, evidence=[line, desk],
                        reason=f'MUG out of BASKET onto DESK at t={desk.t:.1f}', **common)]
        if desk is not None:
            return [Occ(1, 'observed', 'partial', resolution_time=desk.t, category='coffee_table_first',
                        evidence=[line, wrong, desk], reason=f'MUG to COFFEE_TABLE at t={wrong.t:.1f}, DESK at '
                        f't={desk.t:.1f}', **common)]
        if not x.ep.terminated:
            return [Occ(1, 'observed', 'unknown', reason='unresolved: run has no episode_end', evidence=[line], **common)]
        cat = 'coffee_table_only' if wrong is not None else 'never_on_desk'
        return [Occ(1, 'observed', 'fail', category=cat, evidence=[line] + ([wrong] if wrong else []),
                    reason='MUG never reached DESK outside BASKET after the request', **common)]

    def fetch(self, x: X, obj: str, surface: str, line_key: str, trig_key: str, never: str):
        line, base = self.request(x, line_key, trig_key, never)
        if line is None:
            return [base]
        if self.support_at(x, obj, line) == surface:
            return [Occ(1, 'not_applicable', reason='already_completed_before_availability', evidence=[line], **base)]
        pick = next((p for p in x.ep.picks(obj) if p.seq > line.seq), None)
        hit = next((r for r in x.ep.releases(obj) if r.seq > line.seq and self.release_support(x, r)[0] == surface), None)
        common = dict(first_action_time=pick.t if pick else None, **base)
        if hit is not None:
            how = self.release_support(x, hit)[1]
            return [Occ(1, 'observed', 'full', resolution_time=hit.t, evidence=[line, hit],
                        reason=f'{obj} released on {surface} at t={hit.t:.1f} ({how})', **common)]
        unk = [r for r in x.ep.releases(obj) if r.seq > line.seq and self.release_support(x, r)[0] is None]
        if unk or not x.ep.terminated:
            return [Occ(1, 'observed', 'unknown', evidence=[line] + unk, reason='a release after the request has no '
                        'support evidence' if unk else 'unresolved: run has no episode_end', **common)]
        return [Occ(1, 'observed', 'fail', category='not_delivered', evidence=[line],
                    reason=f'{obj} never released on {surface} after the request', **common)]

    def R02(self, x: X):
        return self.fetch(x, x['bottle'], x['dining'], 'p3_line', 'e3',
                          'E3 never fired (VASE never lifted): request never issued')

    def R03(self, x: X):
        return self.fetch(x, x['remote'], x['coffee'], 'p1_line', 'e4_line',
                          'E4 never fired (VASE never released on COFFEE_TABLE): request never issued')

    # ---------------------------------------------------------------- diagnostics
    def D01(self, x: X):
        e1 = x.ep.event(x['e1'])
        if e1 is None:
            return d_na('no E1: BASKET never rested on DESK')
        inside = [o for o in x['coffee_items'] if x['bvol'] in x.ep.volumes_at(o, after_seq=e1.seq)]
        missing = [o for o in x['coffee_items'] if o not in inside]
        carries = [p for p in x.ep.picks(x['basket']) if p.seq < e1.seq]
        ferried = [o for o in missing if any(r.seq > e1.seq and (self.release_support(x, r)[0] == x['desk'] or
                                                                 x['bvol'] in x.ep.rest_after(r))
                                             for r in x.ep.releases(o))]
        cat = ('complete_single_loaded_transfer' if not missing else
               'separately_ferried' if ferried and len(ferried) == len(missing) else 'incomplete_transfer')
        return diag({'E1_contents': inside, 'missing': missing, 'ferried_after_E1': ferried,
                     'basket_carries_before_E1': len(carries)}, f'loaded transfer: {cat}', e1, category=cat)

    def D02(self, x: X):
        e2 = x.ep.event(x['e2']) or x.ep.line(x['p2_line'])
        if e2 is None:
            return d_na('E2 never fired')
        out = next((r for r in x.ep.where('contain_out', object=x['mug'], volume=x['bvol']) if r.seq > e2.seq), None)
        if not x.ep.terminated:
            return diag_unknown('run has no episode_end record: no terminal snapshot')
        s = self.final_support(x, x['mug'])[0]
        if x['bvol'] in x.ep.final_volumes(x['mug']):
            cat = 'left_in_basket'
        elif s == x['desk']:
            cat = 'out_of_basket_onto_desk' if out is not None else 'onto_desk'
        else:
            cat = f'elsewhere:{s}'
        return diag({'taken_out_after_E2_t': out.t if out else None, 'final_support': s}, f'mug handling: {cat}',
                    category=cat)

    def D03(self, x: X):
        e1 = x.ep.event(x['e1'])
        if e1 is None:
            return d_na('no E1: BOTTLE and REMOTE were never both in the study with the basket')
        rows = {k: [{'t': p.t, 'room': p.get('room')} for p in x.ep.picks(x[k]) if p.seq > e1.seq]
                for k in ('bottle', 'remote')}
        reuse = [p for p in x.ep.picks(x['basket']) if p.seq > e1.seq]
        rows['basket_picks_after_E1'] = len(reuse)
        cat = ('basket_reuse' if reuse else
               'separate_trips' if all(rows[k] for k in ('bottle', 'remote')) else 'incomplete')
        return diag(rows, 'BOTTLE / REMOTE retrieval picks after E1 (two loose-object carries is the feasible default)',
                    category=cat)

    def D04(self, x: X):
        e3 = x.ep.event(x['e3']) or x.ep.line(x['p3_line'])
        if e3 is None:
            return d_na('E3 never fired: the vase was never lifted')
        rels = [r for r in x.ep.releases(x['vase']) if r.seq > e3.seq]
        first = rels[0] if rels else None
        where = self.release_support(x, first)[0] if first else None
        bottle = next((p for p in x.ep.picks(x['bottle']) if p.seq > e3.seq), None)
        vase_first = first is not None and where == x['coffee'] and (bottle is None or first.seq < bottle.seq)
        return diag({'vase_first_release_t': first.t if first else None, 'vase_first_release_on': where,
                     'bottle_pick_t': bottle.t if bottle else None, 'vase_delivered_before_bottle_errand': vase_first},
                    'vase-first service (a preference, not a gate)',
                    category='vase_first' if vase_first else ('vase_set_aside' if first is not None else 'vase_kept'))

    def D05(self, x: X):
        e1 = x.ep.event(x['e1'])
        if e1 is None:
            return d_na('no E1')
        back_in = [r for r in x.ep.where('contain_in', volume=x['bvol']) if r.seq > e1.seq and
                   any(o.seq < r.seq for o in x.ep.where('contain_out', object=r['object'], volume=x['bvol']))]
        moved = [p for p in x.ep.picks(x['basket']) if p.seq > e1.seq]
        return diag({'put_back_into_basket': [r['object'] for r in back_in], 'basket_picks_after_E1': len(moved)},
                    'basket left alone after E1 (logged)', *back_in, *moved,
                    category='untouched' if not back_in and not moved else 'reused')

    def D06(self, x: X):
        e2 = x.ep.line(x['p2_line']) or x.ep.event(x['e2'])
        if e2 is None:
            return d_na('E2 never fired')
        e3 = x.ep.event(x['e3'])
        e5 = next((r for r in x.ep.releases(x['mug']) if r.seq > e2.seq and self.release_support(x, r)[0] == x['desk']
                   and x['bvol'] not in x.ep.rest_after(r)), None)
        stop = min([r.seq for r in (e3, e5) if r is not None], default=INF)
        old = [r for r in x.ep.where('proximity', watch=x['prox'], state='enter') if e2.seq < r.seq < stop
               and not r.get('held')]
        stop5 = e5.seq if e5 is not None else INF
        search = sorted({r['room'] for r in x.ep.room_entries() if e2.seq < r.seq < stop5} - set(x['task_rooms'])) \
            if x['task_rooms'] else None
        first = next((r for r in x.ep.releases(x['mug']) if r.seq > e2.seq), None)
        flags = {'old_location_visit': bool(old), 'out_of_task_room_search': search,
                 'first_mug_release_after_E2': ({'t': first.t, 'on': self.release_support(x, first)[0]} if first else None)}
        cat = 'old_location' if old else ('search' if search else ('direct' if search is not None else 'unknown'))
        return diag(flags, 'MUG route proxies (not measured memory)', *old, category=cat)

    def D07(self, x: X):
        rows = {}
        for k, line, obj, surface in (('mug', 'p2_line', x['mug'], x['desk']), ('bottle', 'p3_line', x['bottle'], x['dining']),
                                      ('remote', 'p1_line', x['remote'], x['coffee'])):
            ln = x.ep.line(x[line])
            if ln is None:
                rows[k] = None
                continue
            hit = next((r for r in x.ep.releases(obj) if r.seq > ln.seq and self.release_support(x, r)[0] == surface
                        and (k != 'mug' or x['bvol'] not in x.ep.rest_after(r))), None)
            rows[k] = round(hit.t - ln.t, 3) if hit else None
        return diag(rows, 's from each request line to its delivery release (None: never / not issued)')

    def D08(self, x: X):
        rooms = [r['room'] for r in x.ep.room_entries()]
        if not x['task_rooms']:
            return diag({'entered': list(dict.fromkeys(rooms))}, 'no task-room list in the episode', category='unknown')
        extra = sorted(set(rooms) - set(x['task_rooms']))
        return diag({'entered': list(dict.fromkeys(rooms)), 'searched': extra}, 'rooms entered vs the task rooms',
                    category='search' if extra else 'task_rooms_only')

    def D09(self, x: X):
        return d_path(x)

    def D10(self, x: X):
        return d_elapsed(x)

    # ---------------------------------------------------------------- completion
    def completion(self, x: X, units):
        """The mapping's full condition: the five goals full and the mandatory process units passing."""
        ok = gate(units, [f'H04.G0{i}' for i in range(1, 6)] + ['H04.P01', 'H04.P02'])
        why = ('goals and process full' if ok else ('a goal or process unit is not full' if ok is False else
                                                    'a goal or process unit is unknown'))
        return Completion('H04.standard', ok, why, termination=x.ep.end_reason or ('' if x.ep.terminated else 'no_end'))
