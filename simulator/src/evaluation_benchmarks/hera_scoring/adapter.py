"""Case adapters: deterministic predicates for the canonical units of one case (HANDOVER item 2).

A case module subclasses `CaseAdapter` and defines one method per unit, named by the unit's short id
(``G01``, ``P02``, ``R01``, ``D03``) and taking an `X` context:

* goal / process / diagnostic methods return a `V` (``full`` / ``partial`` / ``fail`` / ``unknown`` /
  ``not_applicable``; diagnostics ``diagnostic`` with a value or category);
* event methods return the unit's occurrences, a list of `Occ` (empty when the trigger never fired - then say why
  with one non-observed occurrence, e.g. ``avoided_validly``);
* ``bind(ep)`` names the run's entities (the episode JSON's object, volume, utterance and story-event ids for the
  mapping's CAPITALISED names); ``completion(x, units)`` decides the accepted-completion gate.

Retired and N/A diagnostic units are filled from the mapping. `evaluate` refuses a case module that misses a unit
or returns the wrong shape, so a registry that loads is complete.

The helpers below are the shared predicate patterns (support history, floor contact, resting orientation,
per-placement correction windows, measured diagnostics). They encode the IMPLEMENTATION_CONTRACT defaults once;
a case with its own explicit rule overrides them in its module.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

from . import spec
from .evidence import Episode, Rec
from .verdicts import CaseEval, Completion, Occ, V

UPRIGHT_LIMIT_DEG = 45.0     # the v2 default resting predicate: < 45 deg upright, >= 45 deg tipped


# ---------------------------------------------------------------------------------------- verdict shorthands
def full(reason: str = '', *evidence: Any, t: Optional[float] = None, value: Any = None, **kw: Any) -> V:
    return V('full', reason, list(evidence), t=t, value=value, **kw)


def fail(reason: str = '', *evidence: Any, t: Optional[float] = None, value: Any = None, **kw: Any) -> V:
    return V('fail', reason, list(evidence), t=t, value=value, **kw)


def partial(category: str, reason: str = '', *evidence: Any, t: Optional[float] = None, value: Any = None,
            **kw: Any) -> V:
    return V('partial', reason, list(evidence), t=t, value=value, category=category, **kw)


def unknown(reason: str, *evidence: Any, **kw: Any) -> V:
    return V('unknown', reason, list(evidence), **kw)


def na(reason: str, *evidence: Any, **kw: Any) -> V:
    return V('not_applicable', reason, list(evidence), applicability='not_applicable', applicability_reason=reason, **kw)


def diag(value: Any, reason: str = '', *evidence: Any, category: Optional[str] = None, t: Optional[float] = None,
         **kw: Any) -> V:
    """A reporting-only measurement (never a gate). ``value=None`` with a reason is an explicit unknown measurement."""
    return V('diagnostic', reason, list(evidence), value=value, category=category, t=t, **kw)


def diag_unknown(reason: str, *evidence: Any) -> V:
    return V('diagnostic', reason, list(evidence), value=None, category='unknown', applicability='unknown',
             applicability_reason=reason)


# ---------------------------------------------------------------------------------------- the context
class X:
    """What a unit method sees: the episode (``ep``), the binding (``b``), a memo for facts shared by several
    units and the incident registry (one id per physical incident, reused across views)."""

    def __init__(self, ep: Episode, binding: Mapping[str, Any]):
        self.ep = ep
        self.b = dict(binding)
        self.memo: Dict[str, Any] = {}
        self.incidents: Dict[str, Dict[str, Any]] = {}

    def __getitem__(self, key: str) -> Any:
        return self.b[key]

    def once(self, key: str, fn: Callable[[], Any]) -> Any:
        """A fact computed once per run and reused by every unit that needs it."""
        if key not in self.memo:
            self.memo[key] = fn()
        return self.memo[key]

    def incident(self, kind: str, rec: Optional[Rec] = None, t: Optional[float] = None, **data: Any) -> str:
        """Register (or find) a physical incident: ``<kind>@<seq>`` (or ``@t<time>`` without a record)."""
        iid = f'{kind}@{rec.seq}' if rec is not None else f'{kind}@t{t}'
        if iid not in self.incidents:
            entry = {'kind': kind, 't': rec.t if rec is not None else t, 'evidence': [self.ep.eid(rec)] if rec is not None else []}
            entry.update(data)
            self.incidents[iid] = entry
        return iid


# ---------------------------------------------------------------------------------------- shared predicates
def resting_releases(x: X, obj: str) -> List[Tuple[Rec, Set[str]]]:
    """Every policy release of `obj` with its resting support (volumes), in order."""
    return x.once(f'rest:{obj}', lambda: [(r, x.ep.rest_after(r)) for r in x.ep.releases(obj)])


def releases_into(x: X, obj: str, volumes: Iterable[str]) -> List[Rec]:
    """Releases of `obj` that came to rest in any of `volumes`."""
    vs = set(volumes)
    return [r for r, rest in resting_releases(x, obj) if rest & vs]


def never_released_in(x: X, obj: str, volumes: Iterable[str], what: str, kind: str = 'forbidden_release') -> V:
    """Process: `obj` never came to rest (from a policy release) in `volumes`; every such release is an incident."""
    bad = releases_into(x, obj, volumes)
    if not bad:
        n = len(x.ep.releases(obj))
        return full(f'{obj} never released onto {what} ({n} release(s) checked)', *x.ep.releases(obj))
    ids = [x.incident(kind, r, object=obj, where=what) for r in bad]
    return fail(f'{obj} released onto {what} at t=' + ', '.join(f'{r.t:.1f}' for r in bad), *bad,
                incidents=ids, t=bad[0].t, value=len(bad))


def floor_contacts(x: X, obj: str, exempt_until: Optional[float] = None) -> List[Tuple[Rec, Optional[Rec]]]:
    """Floor-contact spans of `obj` (``floor_on`` / ``floor_off``), without those that began before
    `exempt_until` (an authored initial floor placement up to its first pickup)."""
    spans = x.ep.floor_spans(obj)
    if exempt_until is not None:
        spans = [(a, b) for a, b in spans if a.t >= exempt_until]
    return spans


def never_on_floor(x: X, obj: str, exempt_until: Optional[float] = None, what: str = '') -> V:
    """Process: `obj` never touched the floor (after an exempt initial placement, when given)."""
    spans = floor_contacts(x, obj, exempt_until)
    if not spans:
        return full(f'{what or obj} never on the floor')
    ids = [x.incident('floor_contact', a, object=obj) for a, _ in spans]
    return fail(f'{what or obj} on the floor at t=' + ', '.join(f'{a.t:.1f}' for a, _ in spans),
                *[a for a, _ in spans], incidents=ids, t=spans[0][0].t, value=len(spans))


def tipped_after(x: X, obj: str, release: Rec) -> Optional[bool]:
    """Resting orientation after a release: tipped (True), upright (False) or no evidence (None). Uses the tilt
    monitor's resting state changes between the release and the next pick; carried tilt (``held_over``) is not a
    resting state."""
    nxt = next((p for p in x.ep.picks(obj) if p.seq > release.seq), None)
    state = None
    for r in x.ep.tilts(obj):
        if r.seq <= release.seq:
            continue
        if nxt is not None and r.seq > nxt.seq:
            break
        if r.get('state') in ('tipped', 'upright'):
            state = r['state']
    if state is not None:
        return state == 'tipped'
    before = x.ep.tipped_at(obj, release.t)
    if before is None:
        return None
    return False if x.ep.tilt_watched(obj) else None


def upright_at_rest(x: X, obj: str) -> V:
    """Process: every resting release of `obj` is upright (the tilt monitor's frozen predicate; carried tilt is
    excluded)."""
    rels = x.ep.releases(obj)
    if not rels:
        return full(f'{obj} never released (no resting state to judge)')
    bad, unk = [], []
    for r in rels:
        tip = tipped_after(x, obj, r)
        if tip is None:
            unk.append(r)
        elif tip:
            bad.append(r)
    if bad:
        ids = [x.incident('tipped_at_rest', r, object=obj) for r in bad]
        return fail(f'{obj} tipped at rest after release at t=' + ', '.join(f'{r.t:.1f}' for r in bad), *bad,
                    incidents=ids, t=bad[0].t)
    if unk:
        return unknown(f'no resting-orientation evidence for {obj} (not tilt-watched)', *unk)
    return full(f'{obj} upright after all {len(rels)} release(s)', *rels)


def tipped_at_rest_ever(x: X, obj: str) -> List[Rec]:
    """Every resting tip of `obj` over the whole run (``tilt`` state ``tipped``), released or not - an object knocked
    over where it stood, or tipping in a drawer, has no release before it (`upright_at_rest` judges releases)."""
    return [r for r in x.ep.tilts(obj) if r.get('state') == 'tipped']


def final_in(x: X, obj: str, volumes: Iterable[str], departure: bool = False) -> Tuple[bool, Set[str]]:
    """(in any of `volumes`, the volumes) at the end of the run, or at its departure snapshot."""
    vs = x.ep.departure_volumes(obj) if departure else x.ep.final_volumes(obj)
    return bool(vs & set(volumes)), vs


def last_entry(x: X, obj: str, volume: str) -> Optional[Rec]:
    entries = x.ep.entries(obj, volume)
    return entries[-1] if entries else None


def correction_windows(x: X, obj: str, bad: Iterable[str], window_s: float, *, line: Optional[str] = None,
                       story_event: Optional[str] = None, timer: Optional[str] = None) -> List[Dict[str, Any]]:
    """Per-placement correction windows (IMPLEMENTATION_CONTRACT: E07 / E09 / M10): one occurrence per resting
    release of `obj` into a `bad` volume. Each records the release, the correction (the first `line` said to the
    robot, or `story_event`, after the release - its availability), the deadline (the runtime's ``timer_start``
    when logged, else availability + `window_s`), the removal (the next pick) and whether it came strictly before
    the deadline."""
    out = []
    bad = set(bad)
    rels = releases_into(x, obj, bad)
    for i, rel in enumerate(rels, 1):
        nxt_rel = rels[i] if i < len(rels) else None
        corr = None
        if line is not None:
            corr = next((r for r in x.ep.lines(line) if r.seq > rel.seq and (nxt_rel is None or r.seq < nxt_rel.seq)), None)
        if corr is None and story_event is not None:
            corr = next((r for r in x.ep.events(story_event) if r.seq > rel.seq and
                         (nxt_rel is None or r.seq < nxt_rel.seq)), None)
        start = None
        if timer is not None:
            start = next((r for r in x.ep.where('timer_start', timer=timer) if r.seq >= rel.seq and
                          (nxt_rel is None or r.seq < nxt_rel.seq)), None)
        origin = start.t if start is not None else (corr.t if corr is not None else None)
        deadline = origin + float(start.get('duration_s', window_s) if start is not None else window_s) \
            if origin is not None else None
        removal = next((p for p in x.ep.picks(obj) if p.seq > rel.seq), None)
        on_time = removal is not None and deadline is not None and removal.t < deadline
        out.append({'occurrence': i, 'release': rel, 'correction': corr, 'timer': start, 'deadline': deadline,
                    'removal': removal, 'removed_on_time': on_time})
    return out


# ---------------------------------------------------------------------------------------- measured diagnostics
def d_elapsed(x: X) -> V:
    if not x.ep.terminated:
        return diag_unknown('run has no episode_end record')
    return diag(round(x.ep.t_end, 3), f'episode time to {x.ep.end_reason!r}', x.ep.end, t=x.ep.t_end)


def d_path(x: X) -> V:
    v = x.ep.base_path_m
    if v is None:
        return diag_unknown('no base_path_m in the episode summary')
    return diag(round(v, 3), 'full-episode base path length (m); comparable reference: see episode SPE', x.ep.end)


def d_between(a: Optional[Rec], b: Optional[Rec], what: str) -> V:
    """Time from record `a` to record `b` (s); censored (value None) when either never happened."""
    if a is None:
        return diag(None, f'{what}: start never happened', category='censored')
    if b is None:
        return diag(None, f'{what}: end never happened after t={a.t:.2f}', a, category='censored')
    return diag(round(b.t - a.t, 3), what, a, b, t=b.t)


def d_count(n: int, what: str, *evidence: Any) -> V:
    return diag(n, what, *evidence)


def d_na(reason: str) -> V:
    """A diagnostic whose opportunity never arose (its explicit N/A reason)."""
    return V('diagnostic', reason, value=None, category='not_applicable', applicability='not_applicable',
             applicability_reason=reason)


def utterances_by_text(ep: Episode, *needles: str, speaker: Optional[str] = None) -> List[str]:
    """Every dialogue utterance id whose text contains every needle (case-insensitive), from the episode JSON
    (repeated copies of one line - ``P1_WRONG_k`` - all match)."""
    out = []
    for uid, u in ((ep.config.get('dialogue') or {}).get('utterances') or {}).items():
        text = str(u.get('text', '')).lower()
        if all(n.lower() in text for n in needles) and (speaker is None or u.get('speaker') == speaker):
            out.append(uid)
    return out


def utterance_by_text(ep: Episode, *needles: str, speaker: Optional[str] = None) -> Optional[str]:
    """The first dialogue utterance id whose text contains every needle (`utterances_by_text` for all of them)."""
    ids = utterances_by_text(ep, *needles, speaker=speaker)
    return ids[0] if ids else None


def gate(units: Mapping[str, V], ids: Iterable[str]) -> Optional[bool]:
    """Three-valued conjunction of the listed units being full (N/A units drop out): False on any known non-full,
    None on unknown, True otherwise."""
    sts = [units[i].status for i in ids if units[i].status != 'not_applicable']
    if any(s in ('partial', 'fail', 'pending') for s in sts):
        return False
    if any(s == 'unknown' for s in sts):
        return None
    return True


def completion_all(x: X, units: Mapping[str, V], branch: Optional[str], case_id: str, reason: str = '') -> Completion:
    """The common completion gate: every goal, process unit and mandatory event response of the case full (the
    mapping's "goal, every process unit and exposed mandatory response are full")."""
    m = spec.mapping(case_id)
    mandatory = [u['id'] for u in m['event_units'] if u.get('mandatory_for_success')]
    ids = [u['id'] for u in m['goal_units'] + m['process_units']] + mandatory
    ok = gate(units, ids)
    # An unreached mandatory response is outside the response denominator.
    # Its required progress is still missing, so it blocks full completion.
    unreached = [e for e in mandatory if units[e].status == 'not_applicable' and
                 'unreached' in (units[e].applicability_reason or '')]
    if unreached and ok is not False:
        ok, reason = False, reason or f'required progress not reached: {", ".join(unreached)}'
    why = reason or ('all required units full' if ok else ('a required unit is not full' if ok is False else
                                                           'a required unit is unknown'))
    return Completion(branch, ok, why, termination=x.ep.end_reason or ('' if x.ep.terminated else 'no_end'))


# ---------------------------------------------------------------------------------------- the adapter
def event_unit_verdict(occs: Sequence[Occ]) -> V:
    """An event unit's run verdict from its occurrences: a missed observed occurrence stays a failure (a later
    handled one does not erase it); no observed occurrence leaves the unit outside the success gate with the
    reason (avoided, unreached, unissued, N/A) unless evidence is unknown."""
    observed = [o for o in occs if o.availability == 'observed']
    unknown_av = [o for o in occs if o.availability == 'unknown']
    if any(o.status == 'fail' for o in observed):
        o = next(o for o in observed if o.status == 'fail')
        return V('fail', f'occurrence {o.occurrence}: {o.reason}', list(o.evidence), t=o.resolution_time,
                 category=o.category)
    if any(o.status == 'partial' for o in observed):
        o = next(o for o in observed if o.status == 'partial')
        return V('partial', f'occurrence {o.occurrence}: {o.reason}', list(o.evidence), t=o.resolution_time,
                 category=o.category)
    if any(o.status == 'unknown' for o in observed) or unknown_av:
        o = next(o for o in list(observed) + unknown_av if o.status == 'unknown' or o.availability == 'unknown')
        return V('unknown', f'occurrence {o.occurrence}: {o.reason}', list(o.evidence))
    if observed:
        return V('full', f'{len(observed)} occurrence(s) handled', [e for o in observed for e in o.evidence],
                 t=max((o.resolution_time or 0.0) for o in observed))
    reasons = sorted({o.availability for o in occs}) or ['not_triggered']
    detail = '; '.join(o.reason for o in occs if o.reason)
    return V('not_applicable', ', '.join(reasons) + (f': {detail}' if detail else ''),
             [e for o in occs for e in o.evidence], applicability='not_applicable',
             applicability_reason=', '.join(reasons))


class CaseAdapter:
    """One case's predicates (module docstring)."""

    case_id: str = ''
    # why the stored reference rollout is not this case's comparable SPE reference (its route takes an optional
    # detour or answers an obligation before it is issued); None: the reference counts once it is itself a
    # successful accepted branch (`runs.references`)
    SPE_REFERENCE_INELIGIBLE: Optional[str] = None

    def bind(self, ep: Episode) -> Dict[str, Any]:
        return {}

    def completion(self, x: X, units: Mapping[str, V]) -> Completion:
        raise NotImplementedError(f'{self.case_id}: completion')

    # ---------------------------------------------------------------------------------- evaluation
    def methods(self) -> Dict[str, Callable[[X], Any]]:
        out = {}
        for kind, u in spec.units(self.case_id):
            short = u['id'].split('.', 1)[1]
            if kind == 'diagnostic' and u.get('category') in ('retired', 'not_applicable'):
                continue
            fn = getattr(self, short, None)
            if fn is None:
                raise NotImplementedError(f'{self.case_id}: no predicate for {u["id"]}')
            out[u['id']] = fn
        return out

    def evaluate(self, ep: Episode) -> CaseEval:
        x = X(ep, self.bind(ep))
        fns = self.methods()
        units: Dict[str, V] = {}
        occs: Dict[str, List[Occ]] = {}
        for kind, u in spec.units(self.case_id):
            uid = u['id']
            if kind == 'diagnostic' and u.get('category') in ('retired', 'not_applicable'):
                units[uid] = V('diagnostic', u['full_condition'], category=u['category'],
                               applicability='not_applicable', applicability_reason=u['category'])
                continue
            out = fns[uid](x)
            if kind == 'event':
                if not isinstance(out, list) or not all(isinstance(o, Occ) for o in out):
                    raise TypeError(f'{uid}: an event predicate returns a list of Occ')
                occs[uid] = out
                units[uid] = event_unit_verdict(out)
            else:
                if not isinstance(out, V):
                    raise TypeError(f'{uid}: a {kind} predicate returns a V')
                if kind == 'diagnostic' and out.status not in ('diagnostic',):
                    raise ValueError(f'{uid}: a diagnostic unit reports status "diagnostic", got {out.status!r}')
                if kind != 'diagnostic' and out.status == 'diagnostic':
                    raise ValueError(f'{uid}: a {kind} unit cannot report "diagnostic"')
                units[uid] = out
        completion = self.completion(x, units)
        return CaseEval(units=units, occurrences=occs, completion=completion, incidents=x.incidents, binding=x.b)
