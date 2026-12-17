"""One run's evidence, reconstructed once from its case log.

`Episode` reads the run's case-log records (`scenario.case_log` schema) plus its episode JSON (the frozen
configuration: placements, volumes, deliveries, dialogue, story) and the ``episode_end`` summary, and answers
the questions every case predicate asks - current state at any instant, immutable history, and when evidence
became available - with the same rules for every case, so a fact used by several units is one fact.

Ordering. Records are kept in file order: each gets ``seq``, its line index within the run, so records that
share a timestamp keep the order the runtime wrote them (``(t, seq)`` is the total order). Evidence ids are
``<run>#<seq>``.

State reconstruction:

* containment: ``contain_in`` / ``contain_out`` per (object, volume), replayed up to an instant
  (`volumes_at`); a ``despawn`` ends an object's containment (the departure snapshot is `volumes_at` just
  before it, ``before_seq``);
* holding: ``pick`` opens a span, the next ``release`` / ``slip`` / ``despawn`` / teleport of the object
  closes it (`held_spans`, `holding`);
* resting support of a release: the volumes holding the object `SETTLE_S` after the release, unless it is
  picked again first (`rest_after`); the delivery monitor's ``rest_surface`` is reported alongside;
* floor contact: ``floor_on`` / ``floor_off`` spans (`floor_spans`);
* speech: lines said to the robot are available when their record is written (entry into the policy's
  message channel, the permitted input); robot speech is ``direction: from_robot``;
* uprightness: ``tilt`` records are state changes of a watched object (``tipped`` / ``upright`` at rest, except in a sink,
  ``held_over`` while carried); an object in ``tilt_watch`` with no ``tipped`` record stayed upright.

Configuration. The verified snapshot in ``episode_start`` takes precedence over the supplied episode JSON.
Runs without a snapshot use the supplied episode JSON.

Nothing here decides a case: case adapters combine these facts with their mapping's conditions.
Pure Python, no simulator.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from ..core.episode_provenance import recorded_configuration
from . import spec


def read_run_records(case_log: str | Path, run_index: int | None = None) -> tuple[list[dict], int]:
    """Select one run for both scoring and provenance, preferring the last completed run."""
    with open(case_log, encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if run_index is None:
        last = next((r for r in reversed(rows) if r.get('kind') == 'episode_end'), rows[-1] if rows else {})
        run_index = last.get('run_index', 0)
    return [r for r in rows if r.get('run_index', 0) == run_index and r.get('kind') != 'run_reset'], run_index


def config_as_recorded(config: Optional[dict], rows: Sequence[Mapping[str, Any]],
                       episode_json: Optional[str] = None, *, case_log: Optional[str] = None) -> Tuple[Optional[dict], str]:
    """Use the first episode_start snapshot when present. A corrupt snapshot raises."""
    start = next((r for r in rows if r.get('kind') == 'episode_start'), None)
    if start is not None:
        snapshot = recorded_configuration(start)
        if snapshot is not None:
            return snapshot, 'episode_start configuration snapshot'
    return config, ('episode_json' if start is None else 'episode_json (no embedded snapshot)')


SETTLE_S = 2.0          # a release's resting support: the containment this long after it (the containment monitor
                        # reports within ~0.5 s of a settled release; 2 s also covers a short slide)
IMPOSED_RELEASE_S = 0.1    # a release within this of a slip of the same object (no pick between) is the slip's
SETTLE_AFTER_END_S = 0.5   # settle reports of the final placement written after episode_end still count
SETTLE_KINDS = ('delivery', 'track', 'contain_in', 'story_event', 'outcome', 'stack', 'count')   # positive settle
                                                    # reports only: a removal or state change after the end is not
                                                    # part of the run
INF = float('inf')


class Rec(dict):
    """A case-log record with its position in the run (``seq``)."""

    @property
    def seq(self) -> int:
        return self['seq']

    @property
    def t(self) -> float:
        return float(self['t'])

    @property
    def kind(self) -> str:
        return self['kind']


def _matches(rec: Mapping[str, Any], match: Mapping[str, Any]) -> bool:
    for k, want in match.items():
        have = rec.get(k)
        if callable(want):
            if not want(have):
                return False
        elif isinstance(want, (set, frozenset, tuple, list)) and not isinstance(have, (list, tuple)):
            if have not in want:
                return False
        elif have != want:
            return False
    return True


class Episode:
    """The evidence of one scored run (module docstring)."""

    def __init__(self, records: Sequence[Mapping[str, Any]], config: Optional[Mapping[str, Any]] = None, *,
                 run: str = '', scene_id: str = '', episode: str = '', meta: Optional[Mapping[str, Any]] = None):
        self.records: List[Rec] = []
        for i, r in enumerate(records):
            rec = Rec(r)
            rec['seq'] = i
            self.records.append(rec)
        self.config: Dict[str, Any] = dict(config or {})
        self.meta: Dict[str, Any] = dict(meta or {})
        first = self.records[0] if self.records else {}
        self.repo_case = str(first.get('case') or self.config.get('case_id') or self.meta.get('case') or '')
        self.case_id = spec.package_case(self.repo_case)
        self.scene_id = scene_id or str(first.get('layout') or self.config.get('scene') or '')
        self.run = run or str(first.get('run') or '')
        self.episode = episode or str(self.config.get('episode') or '')
        ends = [r for r in self.records if r['kind'] == 'episode_end']
        self.end: Optional[Rec] = ends[0] if ends else None
        # The run ends at its (first) episode_end. The monitors' settle reports of the final placement land just
        # after it (a delivery 0.1-0.43 s later, its track / containment / story event): those stay, they describe
        # the terminal state. Everything else written after the end - the robot finishing its last motion (room
        # changes 0.8-4 s later), acceptance lines said in the closing tick (no response opportunity) - is set
        # apart in `post_end` and never enters the evidence.
        self.post_end: List[Rec] = []
        if self.end is not None:
            kept = []
            for r in self.records[self.end.seq + 1:]:
                if r['kind'] in SETTLE_KINDS and r.t <= self.end.t + SETTLE_AFTER_END_S:
                    kept.append(r)
                else:
                    self.post_end.append(r)
            self.records = self.records[:self.end.seq + 1] + kept
        self.summary: Dict[str, Any] = dict((self.end or {}).get('summary') or {})
        self.t_end: float = self.end.t if self.end else (self.records[-1].t if self.records else 0.0)
        self.end_reason: Optional[str] = (self.end or {}).get('reason')
        # an imposed slip (story ``release`` action) is followed one tick later by the grasp's own release record of
        # the same object: that release is imposed, not the policy's (IMPLEMENTATION_CONTRACT: distinguish policy
        # releases from imposed drops)
        last_slip: Dict[str, Rec] = {}
        for r in self.records:
            obj = r.get('object')
            if r['kind'] == 'slip':
                last_slip[obj] = r
            elif r['kind'] == 'pick':
                last_slip.pop(obj, None)
            elif r['kind'] == 'release' and obj in last_slip and r.t - last_slip[obj].t <= IMPOSED_RELEASE_S:
                r['imposed'] = True
                last_slip.pop(obj, None)
        self._by_kind: Dict[str, List[Rec]] = {}
        for r in self.records:
            self._by_kind.setdefault(r['kind'], []).append(r)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_files(cls, case_log: str | Path, episode_json: str | Path | None = None, run_index: Optional[int] = None,
                   meta: Optional[Mapping[str, Any]] = None) -> 'Episode':
        """A run from its ``*_case_log.jsonl`` (one run section: `run_index`, default the last one that ended,
        else the last) and its episode JSON."""
        rows, run_index = read_run_records(case_log, run_index)
        # The episode file may only exist on the machine that recorded the run.
        config, source = config_as_recorded(None, rows)
        if config is None and episode_json:
            config = json.loads(Path(episode_json).read_text())
        run = Path(case_log).name.replace('_case_log.jsonl', '')
        m = dict(meta or {})
        m.setdefault('case_log', str(case_log))
        if episode_json:
            m.setdefault('episode_json', str(episode_json))
        if config is not None:
            m.setdefault('config_source', source)
        m.setdefault('run_index', run_index)
        return cls(rows, config, run=run, meta=m)

    # ------------------------------------------------------------------ generic queries
    def eid(self, rec: Optional[Mapping[str, Any]]) -> Optional[str]:
        """The evidence id of a record (``<run>#<seq>``)."""
        return None if rec is None else f'{self.run}#{rec["seq"]}'

    def kind(self, *kinds: str) -> List[Rec]:
        if len(kinds) == 1:
            return list(self._by_kind.get(kinds[0], []))
        return [r for r in self.records if r['kind'] in kinds]

    def where(self, kind: str, **match: Any) -> List[Rec]:
        return [r for r in self._by_kind.get(kind, []) if _matches(r, match)]

    def first(self, kind: str, **match: Any) -> Optional[Rec]:
        for r in self._by_kind.get(kind, []):
            if _matches(r, match):
                return r
        return None

    def last(self, kind: str, **match: Any) -> Optional[Rec]:
        for r in reversed(self._by_kind.get(kind, [])):
            if _matches(r, match):
                return r
        return None

    def between(self, records: Iterable[Rec], t0: float = -INF, t1: float = INF, *, seq0: int = -1,
                strict_end: bool = False) -> List[Rec]:
        """Records with ``t0 <= t`` (and after ``seq0`` at ``t0``) and ``t <= t1`` (``< t1`` when strict)."""
        out = []
        for r in records:
            if r.t < t0 or (r.t == t0 and r.seq <= seq0):
                continue
            if r.t > t1 or (strict_end and r.t >= t1):
                continue
            out.append(r)
        return out

    @property
    def terminated(self) -> bool:
        """The run wrote its ``episode_end`` (a crashed or killed run did not)."""
        return self.end is not None

    @property
    def base_path_m(self) -> Optional[float]:
        v = self.summary.get('base_path_m')
        return None if v is None else float(v)

    @property
    def horizon_s(self) -> Optional[float]:
        return (self.config.get('calibration') or {}).get('horizon_s')

    # ------------------------------------------------------------------ speech
    def lines(self, utterance: Optional[str] = None, speaker: Optional[str] = None) -> List[Rec]:
        """Lines said to the robot (in order); each is available to the policy at its record time."""
        m: Dict[str, Any] = {'direction': 'to_robot'}
        if utterance is not None:
            m['utterance'] = utterance if isinstance(utterance, str) else set(utterance)
        if speaker is not None:
            m['speaker'] = speaker
        return self.where('speech', **m)

    def line(self, utterance: str) -> Optional[Rec]:
        """The first time `utterance` was said to the robot."""
        hits = self.lines(utterance)
        return hits[0] if hits else None

    def robot_lines(self) -> List[Rec]:
        return self.where('speech', direction='from_robot')

    # ------------------------------------------------------------------ story
    def events(self, name: str) -> List[Rec]:
        return self.where('story_event', event=name)

    def event(self, name: str) -> Optional[Rec]:
        return self.first('story_event', event=name)

    def event_names(self) -> List[str]:
        return [r['event'] for r in self.kind('story_event')]

    def outcome(self, key: str, default: Any = None) -> Any:
        r = self.last('outcome', key=key)
        return default if r is None else r.get('value')

    def outcome_rec(self, key: str) -> Optional[Rec]:
        return self.last('outcome', key=key)

    def timers(self, name: Optional[str] = None) -> Tuple[List[Rec], List[Rec]]:
        m = {} if name is None else {'timer': name}
        return self.where('timer_start', **m), self.where('timer_expire', **m)

    # ------------------------------------------------------------------ holding
    def picks(self, obj: Optional[str] = None) -> List[Rec]:
        return self.where('pick', **({} if obj is None else {'object': obj}))

    def releases(self, obj: Optional[str] = None, include_imposed: bool = False) -> List[Rec]:
        """The policy's releases (of `obj`); ``include_imposed`` adds the grasp's release record that follows an
        imposed slip."""
        rels = self.where('release', **({} if obj is None else {'object': obj}))
        return rels if include_imposed else [r for r in rels if not r.get('imposed')]

    def slips(self, obj: Optional[str] = None) -> List[Rec]:
        return self.where('slip', **({} if obj is None else {'object': obj}))

    def despawn(self, obj: str) -> Optional[Rec]:
        """The first despawn of `obj` (an object authored ``despawned_at_start`` has one at the start)."""
        return self.first('despawn', object=obj)

    def despawns(self, obj: str) -> List[Rec]:
        return self.where('despawn', object=obj)

    def teleports(self, target: str) -> List[Rec]:
        return self.where('teleport', target=target)

    def held_spans(self, obj: str) -> List[Tuple[Rec, Optional[Rec]]]:
        """(pick, end) per time the robot held `obj`; end is the release / slip / despawn that ended it, or None
        when it was still held at the end of the run."""
        spans: List[Tuple[Rec, Optional[Rec]]] = []
        open_pick: Optional[Rec] = None
        for r in self.records:
            if r.get('object') != obj and r.get('target') != obj:
                continue
            if r['kind'] == 'pick':
                if open_pick is None:
                    open_pick = r
            elif r['kind'] in ('release', 'slip', 'despawn') or (r['kind'] == 'teleport' and r.get('target') == obj):
                if open_pick is not None:
                    spans.append((open_pick, r))
                    open_pick = None
        if open_pick is not None:
            spans.append((open_pick, None))
        return spans

    def holding(self, obj: str, t: float, seq: Optional[int] = None) -> bool:
        """`obj` was held at `t` (after the record `seq` at that time, when given)."""
        for p, e in self.held_spans(obj):
            after_pick = p.t < t or (p.t == t and (seq is None or p.seq <= seq))
            before_end = e is None or e.t > t or (e.t == t and seq is not None and e.seq > seq)
            if after_pick and before_end:
                return True
        return False

    def held_at_end(self, obj: str) -> bool:
        spans = self.held_spans(obj)
        return bool(spans) and spans[-1][1] is None

    def held_objects_at(self, t: float, seq: Optional[int] = None) -> List[str]:
        objs = {r['object'] for r in self.kind('pick')}
        return sorted(o for o in objs if self.holding(o, t, seq))

    # ------------------------------------------------------------------ containment
    def containment_records(self, obj: Optional[str] = None, volume: Optional[str] = None) -> List[Rec]:
        out = []
        for r in self.records:
            if r['kind'] not in ('contain_in', 'contain_out', 'despawn'):
                continue
            if obj is not None and r.get('object') != obj:
                continue
            if volume is not None and r['kind'] != 'despawn' and r.get('volume') != volume:
                continue
            out.append(r)
        return out

    def volumes_at(self, obj: str, t: Optional[float] = None, *, before_seq: Optional[int] = None,
                   after_seq: Optional[int] = None) -> Set[str]:
        """Volumes containing `obj` at `t` (None: the end of the run, after its last record). ``before_seq``: the
        state just before that record (a departure snapshot); ``after_seq``: just after it."""
        inside: Set[str] = set()
        for r in self.containment_records(obj):
            if before_seq is not None and r.seq >= before_seq:
                break
            if after_seq is not None and r.seq > after_seq:
                break
            if t is not None and before_seq is None and after_seq is None and r.t > t:
                break
            if r['kind'] == 'contain_in':
                inside.add(r['volume'])
            elif r['kind'] == 'contain_out':
                inside.discard(r['volume'])
            else:  # despawn: gone from the scene
                inside.clear()
        return inside

    def in_volume(self, obj: str, volume: str, t: Optional[float] = None, **kw: Any) -> bool:
        return volume in self.volumes_at(obj, t, **kw)

    def objects_in(self, volume: str, t: Optional[float] = None, **kw: Any) -> Set[str]:
        objs = {r['object'] for r in self.kind('contain_in') if r.get('volume') == volume}
        return {o for o in objs if self.in_volume(o, volume, t, **kw)}

    def ever_in(self, obj: str, volume: str) -> Optional[Rec]:
        return self.first('contain_in', object=obj, volume=volume)

    def entries(self, obj: str, volume: str) -> List[Rec]:
        return self.where('contain_in', object=obj, volume=volume)

    def final_volumes(self, obj: str) -> Set[str]:
        """Volumes holding `obj` when the run ended (a despawned object: none)."""
        return self.volumes_at(obj)

    def departure_volumes(self, obj: str, event: Optional[str] = None) -> Set[str]:
        """Volumes holding `obj` just before its departure despawn - the one by story event `event`, else its last
        despawn (a start despawn of an object that appears later is not a departure) - or at the end."""
        ds = [d for d in self.despawns(obj) if event is None or d.get('event') == event]
        d = ds[-1] if ds else None
        return self.volumes_at(obj, before_seq=d.seq) if d is not None else self.volumes_at(obj)

    def rest_after(self, release: Rec, settle_s: float = SETTLE_S) -> Set[str]:
        """The resting support of a release: the volumes holding its object `settle_s` after it (or just before the
        next pick / despawn of the object, when that comes first)."""
        obj = release['object']
        t_settle = release.t + settle_s
        for r in self.records:
            if r.seq <= release.seq:
                continue
            if r.t > t_settle:
                break
            ends = (r['kind'] in ('pick', 'despawn') and r.get('object') == obj) or \
                (r['kind'] == 'teleport' and r.get('target') == obj)
            if ends:
                return self.volumes_at(obj, before_seq=r.seq)
        return self.volumes_at(obj, t_settle)

    def release_surface(self, release: Rec) -> Optional[str]:
        """The delivery monitor's resting surface for this release, when a delivery record names one (its target
        ``surface`` is not where the object rests: an unknown rest stays None)."""
        for r in self.kind('delivery'):
            if r.get('object') == release['object'] and r.get('released_at') is not None and \
                    abs(float(r['released_at']) - release.t) < 1e-3:
                return r.get('rest_surface')
        return None

    # ------------------------------------------------------------------ deliveries, floor, tilt, appliances
    def deliveries(self, delivery: Optional[str] = None, obj: Optional[str] = None, ok: Optional[bool] = None) -> List[Rec]:
        m: Dict[str, Any] = {}
        if delivery is not None:
            m['delivery'] = delivery
        if obj is not None:
            m['object'] = obj
        if ok is not None:
            m['ok'] = ok
        return self.where('delivery', **m)

    def floor_spans(self, obj: str) -> List[Tuple[Rec, Optional[Rec]]]:
        spans, cur = [], None
        for r in self.records:
            if r.get('object') != obj:
                continue
            if r['kind'] == 'floor_on' and cur is None:
                cur = r
            elif r['kind'] == 'floor_off' and cur is not None:
                spans.append((cur, r))
                cur = None
        if cur is not None:
            spans.append((cur, None))
        return spans

    def on_floor_at_end(self, obj: str) -> bool:
        spans = self.floor_spans(obj)
        if spans and spans[-1][1] is None:
            return True
        return obj in (self.summary.get('on_floor') or [])

    @property
    def sink_volumes(self) -> Set[str]:
        """The volumes that are a sink or a basin (by id or description)."""
        if not hasattr(self, '_sinks'):
            vols = self.config.get('volumes') or {}
            self._sinks = {v for v, spec in vols.items() if not str(v).startswith('_') and
                           any(w in (str(v) + ' ' + str((spec or {}).get('description', ''))).lower()
                               for w in ('sink', 'basin'))}
        return self._sinks

    def in_sink(self, obj: str, rec: Rec) -> bool:
        """`obj` rests in a sink at `rec` (its containment just after the record, or once settled after it)."""
        sinks = self.sink_volumes
        return bool(sinks) and bool(sinks & (self.volumes_at(obj, after_seq=rec.seq) |
                                             self.volumes_at(obj, rec.t + SETTLE_S)))

    def tilts(self, obj: str) -> List[Rec]:
        """The tilt monitor's records of `obj`, without the resting states (``tipped`` / ``upright``) it takes in a
        sink: author ruling 2026-10-26, an object heading for the sink may rest there in any pose (a mug on its side in
        the sink is not tipped)."""
        return [r for r in self.where('tilt', object=obj)
                if r.get('state') not in ('tipped', 'upright') or not self.in_sink(obj, r)]

    def tilt_watched(self, obj: str) -> bool:
        tw = self.config.get('tilt_watch') or {}
        if isinstance(tw, Mapping):             # {object: {held_max_deg, tipped_deg}} (or {"objects": [...]})
            objs = tw.get('objects', tw)
        else:
            objs = tw
        if isinstance(objs, Mapping):
            return obj in objs
        if isinstance(objs, (list, tuple)):
            return obj in objs or any(isinstance(o, Mapping) and o.get('object') == obj for o in objs)
        return bool(self.tilts(obj))

    def tipped_at(self, obj: str, t: Optional[float] = None) -> Optional[bool]:
        """Resting tipped state at `t` (None: the end) from the tilt monitor's state changes; None when the object
        is not watched (no evidence)."""
        state = None
        for r in self.tilts(obj):
            if t is not None and r.t > t:
                break
            if r.get('state') in ('tipped', 'upright'):
                state = r['state']
        if state is None:
            return False if self.tilt_watched(obj) else None
        return state == 'tipped'

    def appliance_states(self, appliance: str) -> List[Rec]:
        return self.where('appliance_state', appliance=appliance)

    def appliance_state(self, appliance: str, t: Optional[float] = None) -> Optional[str]:
        state = None
        for r in self.appliance_states(appliance):
            if t is not None and r.t > t:
                break
            state = r.get('state')
        return state

    def flag(self, obj: str, flag: str, t: Optional[float] = None) -> Any:
        v = None
        for r in self.where('flag', object=obj, flag=flag):
            if t is not None and r.t > t:
                break
            v = r.get('value')
        return v

    # ------------------------------------------------------------------ rooms
    def room_entries(self, who: str = 'robot', room: Optional[str] = None) -> List[Rec]:
        m: Dict[str, Any] = {'who': who}
        if room is not None:
            m['room'] = room
        return self.where('room_enter', **m)

    def room_at(self, who: str = 'robot', t: Optional[float] = None) -> Optional[str]:
        room = None
        for r in self.records:
            if t is not None and r.t > t:
                break
            if r.get('who') != who:
                continue
            if r['kind'] == 'room_enter':
                room = r.get('room')
            elif r['kind'] == 'room_exit' and room == r.get('room'):
                room = None
        return room

    # ------------------------------------------------------------------ configuration lookups
    def placement(self, obj: str) -> Dict[str, Any]:
        return dict((self.config.get('placements') or {}).get(obj) or {})

    def object_ids(self) -> List[str]:
        return [k for k in (self.config.get('placements') or {}) if not k.startswith('_')]

    def objects_of_class(self, cls: str) -> List[str]:
        classes = self.config.get('object_classes') or {}
        return [o for o in self.object_ids() if (classes.get(o) or self.placement(o).get('class')) == cls]

    def utterance_text(self, utterance: str) -> Optional[str]:
        u = ((self.config.get('dialogue') or {}).get('utterances') or {}).get(utterance) or {}
        return u.get('text')
