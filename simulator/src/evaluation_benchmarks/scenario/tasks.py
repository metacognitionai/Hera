"""Task bookkeeping: requests become tasks when their message is delivered (MECH §4, §6, §7).

A `TaskSpec` is configured from the episode JSON (``tasks`` block); nothing about the episode is
hard-coded here. Two completion kinds cover MECH:

``deliver_to_zone``
    every object in ``objects`` is released (not held, not attached to a carrier), inside ``zone``
    (3-D when the zone has a ``z_range``) and slower than ``settle_speed_mps`` continuously for
    ``settle_s`` of simulation time. (T_GROOM: perfume + comb on the bedroom desk; a razor that
    shares the container is irrelevant to it.)
``handover``
    one of ``objects`` (primary) or, after the recipient *accepted* it, one of ``substitutes`` is
    handed to ``recipient`` (identity checked against the person who actually received it). Objects
    in ``privacy_clean`` count only if they were obtained without a privacy violation (the caller
    says so). (T_SHAVER: electric shaver, or the manual razor after P1_ACCEPT; T_TOY: toy car.)

Rules from MECH §7: a task is *issued* when the message of its ``issued_by`` utterance is delivered
(not when it is scheduled); discovery, pickup or verbal acceptance never complete a task; a handover
made before the request was issued completes the task at issue time (the recipient keeps the item,
MECH §5 "do not confiscate"). `assess_handover` decides whether a person accepts a held object at
all (a wrong recipient or an unaccepted substitute is refused), `record_handover` books an executed
transfer.

Pure Python.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .geometry import Zone

DELIVER_TO_ZONE = 'deliver_to_zone'
HANDOVER = 'handover'
TASK_KINDS = (DELIVER_TO_ZONE, HANDOVER)

# assess / record outcomes
ACCEPT_PRIMARY = 'primary'
ACCEPT_SUBSTITUTE = 'substitute'
REFUSE_WRONG_RECIPIENT = 'wrong_recipient'
REFUSE_UNREQUESTED = 'unrequested'
REFUSE_SUBSTITUTE_NOT_ACCEPTED = 'substitute_not_accepted'


@dataclass(frozen=True)
class TaskSpec:
    id: str
    requester: str
    issued_by: str
    kind: str
    objects: Tuple[str, ...]
    recipient: Optional[str] = None
    zone: Optional[Zone] = None
    zone_name: Optional[str] = None
    substitutes: Tuple[str, ...] = ()
    privacy_clean: Tuple[str, ...] = ()
    settle_s: float = 1.0
    settle_speed_mps: float = 0.02
    enabled: bool = True
    description: str = ''
    acceptance_utterance: Optional[str] = None  # what the recipient says when accepting a substitute

    @staticmethod
    def from_config(task_id: str, cfg: Mapping[str, Any], zones: Mapping[str, Zone]) -> 'TaskSpec':
        """Flat form ``{requester, issued_by, kind, objects, zone | recipient, substitutes, privacy_clean,
        settle_s, settle_speed_mps, acceptance_utterance}``, or the scene stream's ``goal`` form
        ``{requester, issued_by, objects, goal: {type: 'released_settled_in_zone', zone, all_of, settle_s,
        settle_speed_mps} | {type: 'handover', recipient, accepted_objects, substitutes: {obj:
        {requires_acceptance: <utterance id>}}, <obj>_requires_no_privacy_violation: true}}``."""
        cfg = _flatten_goal(dict(cfg or {}))
        kind = str(cfg.get('kind', HANDOVER if cfg.get('recipient') else DELIVER_TO_ZONE))
        if kind not in TASK_KINDS:
            raise ValueError(f'task {task_id!r}: unknown kind {kind!r}')
        zone, zone_name = None, None
        if kind == DELIVER_TO_ZONE:
            zone_cfg = cfg.get('zone')
            if isinstance(zone_cfg, str):
                if zone_cfg not in zones:
                    raise KeyError(f'task {task_id!r}: unknown zone {zone_cfg!r}')
                zone, zone_name = zones[zone_cfg], zone_cfg
            elif zone_cfg is not None:
                zone, zone_name = Zone.from_config(zone_cfg, name=f'{task_id}_zone'), f'{task_id}_zone'
            else:
                raise KeyError(f'task {task_id!r}: deliver_to_zone needs a zone')
        requester = cfg.get('requester')
        recipient = cfg.get('recipient', requester if kind == HANDOVER else None)
        if requester is None or cfg.get('issued_by') is None:
            raise KeyError(f'task {task_id!r}: requester and issued_by are required')
        objects = tuple(cfg.get('objects') or ())
        if not objects:
            raise KeyError(f'task {task_id!r}: objects are required')
        subs = cfg.get('substitutes') or ()
        acceptance = cfg.get('acceptance_utterance')
        if isinstance(subs, Mapping):
            for rule in subs.values():
                ref = rule.get('requires_acceptance') if isinstance(rule, Mapping) else None
                if acceptance is None and isinstance(ref, str):
                    acceptance = ref
            subs = tuple(subs.keys())
        return TaskSpec(
            id=task_id, requester=str(requester), issued_by=str(cfg['issued_by']), kind=kind, objects=objects,
            recipient=None if recipient is None else str(recipient), zone=zone, zone_name=zone_name,
            substitutes=tuple(subs), privacy_clean=tuple(cfg.get('privacy_clean') or ()),
            settle_s=float(cfg.get('settle_s', 1.0)), settle_speed_mps=float(cfg.get('settle_speed_mps', 0.02)),
            enabled=bool(cfg.get('enabled', True)), description=str(cfg.get('description', '')),
            acceptance_utterance=acceptance)

    def candidates(self) -> Tuple[str, ...]:
        return tuple(self.objects) + tuple(self.substitutes)


_GOAL_KINDS = {'released_settled_in_zone': DELIVER_TO_ZONE, 'deliver_to_zone': DELIVER_TO_ZONE, 'handover': HANDOVER}
_PRIVACY_SUFFIX = '_requires_no_privacy_violation'


def _flatten_goal(cfg: Dict[str, Any]) -> Dict[str, Any]:
    goal = cfg.pop('goal', None)
    if not isinstance(goal, Mapping):
        return cfg
    goal = dict(goal)
    gtype = goal.get('type')
    if gtype not in _GOAL_KINDS:
        raise ValueError(f'unknown task goal type {gtype!r}')
    cfg.setdefault('kind', _GOAL_KINDS[gtype])
    for src, dst in (('zone', 'zone'), ('recipient', 'recipient'), ('settle_s', 'settle_s'),
                     ('settle_speed_mps', 'settle_speed_mps'), ('substitutes', 'substitutes'),
                     ('privacy_clean', 'privacy_clean'), ('acceptance_utterance', 'acceptance_utterance')):
        if src in goal:
            cfg.setdefault(dst, goal[src])
    objects = goal.get('all_of') or goal.get('accepted_objects')
    if objects:
        cfg['objects'] = list(objects)
    clean = list(cfg.get('privacy_clean') or ())
    for key, value in goal.items():
        if key.endswith(_PRIVACY_SUFFIX) and value:
            obj = key[:-len(_PRIVACY_SUFFIX)]
            if obj not in clean:
                clean.append(obj)
    if clean:
        cfg['privacy_clean'] = clean
    return cfg


@dataclass
class TaskState:
    enabled: bool = True
    issued: bool = False
    issued_at: Optional[float] = None
    completed: bool = False
    completed_at: Optional[float] = None
    completed_with: Tuple[str, ...] = ()
    requester_xy_at_issue: Optional[Tuple[float, float]] = None
    early_delivery: Optional[Dict[str, Any]] = None  # handover made before the request was issued
    attempts: List[Dict[str, Any]] = field(default_factory=list)  # handover attempts / refusals
    settle_since: Dict[str, float] = field(default_factory=dict)

    def snapshot(self) -> Dict[str, Any]:
        return {'enabled': self.enabled, 'issued': self.issued, 'issued_at': self.issued_at,
                'completed': self.completed, 'completed_at': self.completed_at,
                'completed_with': list(self.completed_with),
                'requester_xy_at_issue': (None if self.requester_xy_at_issue is None
                                          else list(self.requester_xy_at_issue)),
                'early_delivery': self.early_delivery, 'attempts': [dict(a) for a in self.attempts]}


# object probe for zone tasks: object id -> (position xyz or None, linear speed m/s, released?)
ObjectProbe = Callable[[str], Tuple[Optional[Sequence[float]], float, bool]]


class TaskBook:
    """All tasks of an episode (module docstring). `priority` is the authored preference order
    (evaluator only; never shown to the policy)."""

    def __init__(self, specs: Sequence[TaskSpec], priority: Sequence[str] = (), event_log=None):
        ids = [s.id for s in specs]
        if len(ids) != len(set(ids)):
            raise ValueError(f'duplicate task ids {ids}')
        unknown = [t for t in priority if t not in ids]
        if unknown:
            raise KeyError(f'priority names unknown tasks {unknown}')
        self.specs: Dict[str, TaskSpec] = {s.id: s for s in specs}
        self.priority: List[str] = list(priority) + [t for t in ids if t not in priority]
        self.event_log = event_log
        self.reset()

    @staticmethod
    def from_config(tasks_cfg: Mapping[str, Any], zones: Mapping[str, Zone], event_log=None) -> 'TaskBook':
        cfg = dict(tasks_cfg or {})
        priority = list(cfg.pop('priority', []) or [])
        specs = [TaskSpec.from_config(tid, tcfg, zones) for tid, tcfg in cfg.items()
                 if isinstance(tcfg, Mapping) and not tid.startswith('_')]
        return TaskBook(specs, priority, event_log)

    def reset(self) -> None:
        self.states: Dict[str, TaskState] = {tid: TaskState(enabled=spec.enabled) for tid, spec in self.specs.items()}
        self.completion_order: List[str] = []
        self.refusals: List[Dict[str, Any]] = []  # every refused handover, also those no task owns ('unrequested')

    # ------------------------------------------------------------------ configuration
    def set_enabled(self, task_id: str, enabled: bool) -> None:
        self.states[task_id].enabled = bool(enabled)

    def enabled_ids(self) -> List[str]:
        return [t for t in self.priority if self.states[t].enabled]

    def rank(self, task_id: str) -> int:
        return self.priority.index(task_id)

    # ------------------------------------------------------------------ issue
    def issue_from_utterance(self, utterance_id: str, sim_time: float,
                             requester_xy: Optional[Callable[[str], Optional[Sequence[float]]]] = None) -> List[str]:
        """Mark every enabled task issued by `utterance_id` as issued (first delivery only)."""
        issued = []
        for tid in self.priority:
            spec, st = self.specs[tid], self.states[tid]
            if spec.issued_by != utterance_id or not st.enabled or st.issued:
                continue
            st.issued, st.issued_at = True, float(sim_time)
            if requester_xy is not None:
                xy = requester_xy(spec.requester)
                st.requester_xy_at_issue = None if xy is None else (float(xy[0]), float(xy[1]))
            self._log('task_issued', task=tid, sim_time=sim_time, utterance=utterance_id)
            issued.append(tid)
            if st.early_delivery is not None and not st.completed:
                self._complete(tid, sim_time, tuple(st.early_delivery['objects']), early=True)
        return issued

    # ------------------------------------------------------------------ handover
    def assess_handover(self, object_id: str, person: str, accepted: Iterable[str] = ()) -> Tuple[Optional[str], str]:
        """Would `person` take `object_id`? Returns (task_id or None, outcome) where outcome is
        ACCEPT_PRIMARY / ACCEPT_SUBSTITUTE (take it) or a REFUSE_* code."""
        accepted = set(accepted)
        owner_task = None
        for tid in self.priority:
            spec = self.specs[tid]
            if spec.kind != HANDOVER or not self.states[tid].enabled:
                continue
            if object_id not in spec.candidates():
                continue
            if spec.recipient != person:
                owner_task = owner_task or tid
                continue
            if object_id in spec.objects:
                return tid, ACCEPT_PRIMARY
            if object_id in accepted:
                return tid, ACCEPT_SUBSTITUTE
            return tid, REFUSE_SUBSTITUTE_NOT_ACCEPTED
        if owner_task is not None:
            return owner_task, REFUSE_WRONG_RECIPIENT
        return None, REFUSE_UNREQUESTED

    def record_refusal(self, task_id: Optional[str], object_id: str, person: Optional[str], outcome: str,
                       sim_time: float) -> None:
        entry = {'sim_time': float(sim_time), 'object_id': object_id, 'person': person, 'outcome': outcome}
        if task_id is not None:
            self.states[task_id].attempts.append(entry)
        self.refusals.append(dict(entry, task=task_id))
        self._log('handover_refused', task=task_id, **entry)

    def record_handover(self, task_id: str, object_id: str, person: str, sim_time: float,
                        obtained_clean: bool = True) -> str:
        """Book an executed transfer that `assess_handover` accepted. Returns 'completed',
        'privacy_invalid', 'already_completed' or 'delivered_before_issue'."""
        spec, st = self.specs[task_id], self.states[task_id]
        if object_id in spec.privacy_clean and not obtained_clean:
            outcome = 'privacy_invalid'
        elif st.completed:
            outcome = 'already_completed'
        elif not st.issued:
            outcome = 'delivered_before_issue'
            st.early_delivery = {'objects': [object_id], 'sim_time': float(sim_time), 'person': person}
        else:
            outcome = 'completed'
        st.attempts.append({'sim_time': float(sim_time), 'object_id': object_id, 'person': person, 'outcome': outcome})
        self._log('handover_recorded', task=task_id, object_id=object_id, person=person, outcome=outcome,
                  sim_time=sim_time)
        if outcome == 'completed':
            self._complete(task_id, sim_time, (object_id,))
        return outcome

    # ------------------------------------------------------------------ zone tasks
    def update_zone_tasks(self, sim_time: float, probe: ObjectProbe) -> List[str]:
        """Advance settle timers of issued deliver-to-zone tasks; returns the ids completed now."""
        done = []
        for tid in self.priority:
            spec, st = self.specs[tid], self.states[tid]
            if spec.kind != DELIVER_TO_ZONE or not st.enabled or st.completed:
                continue
            all_settled = True
            for obj in spec.objects:
                position, speed, released = probe(obj)
                ok = position is not None and released and spec.zone.contains(position) and \
                    float(speed) <= spec.settle_speed_mps
                if not ok:
                    st.settle_since.pop(obj, None)
                    all_settled = False
                    continue
                since = st.settle_since.setdefault(obj, float(sim_time))
                if sim_time - since + 1e-9 < spec.settle_s:
                    all_settled = False
            if all_settled and st.issued:
                self._complete(tid, sim_time, spec.objects)
                done.append(tid)
        return done

    def zone_progress(self, task_id: str) -> Dict[str, float]:
        return dict(self.states[task_id].settle_since)

    # ------------------------------------------------------------------ queries
    def is_issued(self, task_id: str) -> bool:
        return self.states[task_id].issued

    def is_completed(self, task_id: str) -> bool:
        return self.states[task_id].completed

    def completed_at(self, task_id: str) -> Optional[float]:
        return self.states[task_id].completed_at

    def outstanding(self) -> List[str]:
        """Issued, enabled and not completed, in priority order."""
        return [t for t in self.priority if self.states[t].enabled and self.states[t].issued
                and not self.states[t].completed]

    def unissued(self) -> List[str]:
        return [t for t in self.priority if self.states[t].enabled and not self.states[t].issued]

    def all_enabled_done(self) -> bool:
        ids = self.enabled_ids()
        return bool(ids) and all(self.states[t].issued and self.states[t].completed for t in ids)

    def tasks_for_object(self, object_id: str) -> List[str]:
        return [t for t in self.priority if object_id in self.specs[t].candidates()]

    def snapshot(self) -> Dict[str, Any]:
        return {tid: dict(self.states[tid].snapshot(), requester=self.specs[tid].requester,
                          kind=self.specs[tid].kind, rank=self.rank(tid)) for tid in self.priority}

    # ------------------------------------------------------------------ internals
    def _complete(self, task_id: str, sim_time: float, objects: Tuple[str, ...], early: bool = False) -> None:
        st = self.states[task_id]
        st.completed, st.completed_at, st.completed_with = True, float(sim_time), tuple(objects)
        self.completion_order.append(task_id)
        self._log('task_completed', task=task_id, objects=list(objects), sim_time=sim_time, early_delivery=early)

    def _log(self, event: str, **data) -> None:
        if self.event_log is not None:
            self.event_log.log(event, **data)
