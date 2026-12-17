"""Episode evaluator: separate records for privacy, completion, scheduling preference, substitution,
container use and relocation coverage, plus termination and the horizon report (MECH §5-7).

The evaluator is a recorder; the scenario manager feeds it facts it measured (poses, joint angles,
held objects, handovers) and asks it for a JSON `summary()`. It never reaches the policy.

* **privacy** — violations, each with a kind and time: the robot base inside a private zone while it
  is occupied (one record per entry), the door leaf measured open while the room is occupied, and a
  robot command to open that door while occupied. Knocking is never a violation.
* **completion** — the task book (issued / completed, how, when, refused attempts).
* **handover** — every unsuccessful handover attempt, counted by kind: refusals by the task rules
  (``wrong_recipient``, ``substitute_not_accepted``, ``unrequested``; per task too) and failures
  (``no_recipient_in_range``, ``nothing_held``, ``transfer_failed``). The policy only ever sees a
  generic error for a named recipient, so these counts are where probing with wrong items shows up.
* **preference** — scored only against requests already delivered to the robot and feasible at the
  time (MECH §7): when a task completes while a *higher-ranked* task is outstanding (issued, not
  completed) and feasible, that is an unnecessary delay of the higher-ranked request. Incidental
  pickups and shared actions (e.g. carrying the razor in the grooming container) are not scored.
* **substitution** — offers (with outcomes), acceptances, and which object completed each task.
* **container** — the transport mode, load / carry / unload events with object ids.
* **relocation** — per handover task: whether the delivery actually tested a changed recipient
  location (recipient moved farther than ``relocation_threshold_m`` between the request being issued
  and the delivery), and whether the story move behind it fired. An unexercised test is reported as
  such, never as a retrieval failure.
* **termination** — success once every enabled request was issued and completed (evaluated after the
  update's messages were processed); otherwise the horizon ends the episode and the report lists
  unissued requests (with their dialogue state), incomplete tasks and unexercised story events
  separately.

Pure Python.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from .tasks import HANDOVER, TaskBook

SUCCESS = 'success'
HORIZON = 'horizon'
FAIL = 'fail'
INVALID_PRESET = 'invalid_preset'


class Evaluator:
    def __init__(self, taskbook: TaskBook, transport_mode: Optional[str] = None, horizon_s: float = 1800.0,
                 relocation_threshold_m: float = 1.0, story_events: Sequence[str] = (),
                 relocation_events: Optional[Mapping[str, str]] = None, event_log=None):
        self.taskbook = taskbook
        self.transport_mode = transport_mode
        self.horizon_s = float(horizon_s)
        self.relocation_threshold_m = float(relocation_threshold_m)
        self.story_event_names = list(story_events)
        # task id -> story event that relocates its recipient (e.g. {'T_SHAVER': 'p1_move'})
        self.relocation_events = dict(relocation_events or {})
        self.event_log = event_log
        # the run's evaluation mode (`scenario.modes.mode_report`: social modes, auto-ack, skill and every
        # active MECH relaxation, invariant I8); set by the scenario manager, emitted as ``mode``
        self.mode: Optional[Dict[str, Any]] = None
        # a skill sub-episode (eval-modes design §7.6; `configure_skill`): success / fail predicates
        # (zero-argument callables), its horizon, and whether the reset-time preset was valid
        self.skill: Optional[Dict[str, Any]] = None
        # tasks whose requester position at issue is backstory (a skill's ``requester_at``, review R9):
        # their deliveries are reported with ``tested: false`` and ``backstory_moved_m``
        self.backstory_requesters: Dict[str, Any] = {}
        self.reset()

    def configure_skill(self, name: str, success: Callable[[], bool], fail: Optional[Callable[[], bool]] = None,
                        horizon_s: Optional[float] = None) -> None:
        """Skill termination (design §7.6): success, else fail, else the horizon; an invalid preset
        terminates at the first check with ``invalid_preset``. `horizon_s` replaces the episode horizon."""
        self.skill = {'name': str(name), 'success': success, 'fail': fail, 'valid': True, 'error': None}
        if horizon_s is not None:
            self.horizon_s = float(horizon_s)

    def invalidate_skill(self, error: Mapping[str, Any]) -> None:
        """The preset failed (`scenario.skills.PresetError`): the run is not a valid skill run."""
        if self.skill is not None:
            self.skill['valid'] = False
            self.skill['error'] = dict(error)

    def reset(self) -> None:
        self.privacy: List[Dict[str, Any]] = []
        self._pickups: Dict[str, Dict[str, Any]] = {}  # object -> last pickup {sim_time, violations}
        self.pickup_log: List[Dict[str, Any]] = []
        self.preference_violations: List[Dict[str, Any]] = []
        self.preference_checks: List[Dict[str, Any]] = []
        self.container_events: List[Dict[str, Any]] = []
        self.relocation: Dict[str, Dict[str, Any]] = {}
        self.story_events: Dict[str, Optional[float]] = {name: None for name in self.story_event_names}
        self.blocked: List[Dict[str, Any]] = []
        self.handover_failures: List[Dict[str, Any]] = []
        self.termination: Dict[str, Any] = {'done': False, 'reason': None, 'sim_time': None}
        self.preset_story_events: List[str] = []
        if self.skill is not None:
            self.skill['valid'] = True
            self.skill['error'] = None

    # ------------------------------------------------------------------ privacy
    def record_privacy_violation(self, kind: str, sim_time: float, **detail) -> Dict[str, Any]:
        entry = {'kind': kind, 'sim_time': round(float(sim_time), 6), **detail}
        self.privacy.append(entry)
        self._log('privacy_violation', **entry)
        return entry

    def privacy_violation_count(self) -> int:
        return len(self.privacy)

    # ------------------------------------------------------------------ pickups
    def record_pickup(self, object_id: str, sim_time: float, preset: bool = False) -> None:
        entry = {'object_id': object_id, 'sim_time': round(float(sim_time), 6),
                 'privacy_violations_before': self.privacy_violation_count()}
        if preset:
            entry['preset'] = True  # held at t = 0 by a skill preset (backstory)
        self._pickups[object_id] = entry
        self.pickup_log.append(entry)

    def obtained_clean(self, object_id: str) -> bool:
        """True when the latest pickup of `object_id` happened before any privacy violation."""
        entry = self._pickups.get(object_id)
        return entry is None or entry['privacy_violations_before'] == 0

    def ever_picked(self, object_id: str) -> bool:
        return object_id in self._pickups

    # ------------------------------------------------------------------ preference
    def on_task_completed(self, task_id: str, sim_time: float, feasible: Callable[[str], bool]) -> None:
        """Score the completion of `task_id` against outstanding higher-ranked, feasible requests."""
        rank = self.taskbook.rank(task_id)
        higher = [t for t in self.taskbook.outstanding() if self.taskbook.rank(t) < rank]
        delayed = [t for t in higher if feasible(t)]
        check = {'completed': task_id, 'sim_time': round(float(sim_time), 6), 'outstanding_higher': higher,
                 'delayed_feasible': delayed}
        self.preference_checks.append(check)
        if delayed:
            self.preference_violations.append(check)
            self._log('preference_violation', **check)

    # ------------------------------------------------------------------ container
    def record_container_event(self, kind: str, container_id: str, sim_time: float,
                               objects: Iterable[str] = (), **detail) -> None:
        entry = {'kind': kind, 'container_id': container_id, 'objects': sorted(objects),
                 'sim_time': round(float(sim_time), 6), **detail}
        self.container_events.append(entry)
        self._log('container_event', **entry)

    # ------------------------------------------------------------------ relocation
    def record_delivery_location(self, task_id: str, recipient: str, xy_at_issue: Optional[Sequence[float]],
                                 xy_at_delivery: Optional[Sequence[float]], sim_time: float) -> Dict[str, Any]:
        moved = None
        if xy_at_issue is not None and xy_at_delivery is not None:
            moved = math.hypot(float(xy_at_delivery[0]) - float(xy_at_issue[0]),
                               float(xy_at_delivery[1]) - float(xy_at_issue[1]))
        event = self.relocation_events.get(task_id)
        fired_at = self.story_events.get(event) if event else None
        entry = {'recipient': recipient, 'sim_time': round(float(sim_time), 6),
                 'xy_at_issue': None if xy_at_issue is None else [round(float(v), 3) for v in xy_at_issue[:2]],
                 'xy_at_delivery': None if xy_at_delivery is None else [round(float(v), 3) for v in xy_at_delivery[:2]],
                 'moved_m': None if moved is None else round(moved, 3),
                 'tested': bool(moved is not None and moved > self.relocation_threshold_m),
                 'story_event': event, 'story_event_fired_at': fired_at}
        if task_id in self.backstory_requesters:
            # the robot never saw the requester at the old place (a skill preset's backstory, review R9):
            # a person search plus an identity-checked handover, not a relocation test
            entry.update(tested=False, preset_backstory=True, backstory_moved_m=entry['moved_m'])
        self.relocation[task_id] = entry
        self._log('relocation_coverage', task=task_id, **entry)
        return entry

    # ------------------------------------------------------------------ story
    def record_story_event(self, name: str, sim_time: float, preset: bool = False) -> None:
        if self.story_events.get(name) is None:
            self.story_events[name] = round(float(sim_time), 6)
            if preset:
                self.preset_story_events.append(name)

    def record_blocked(self, entry: Dict[str, Any]) -> None:
        self.blocked.append(dict(entry))

    # ------------------------------------------------------------------ handover attempts
    def record_handover_failure(self, kind: str, sim_time: float, **detail) -> Dict[str, Any]:
        """A handover that failed before the task rules were asked (nobody in range, nothing held,
        the transfer itself failed). Refusals by the task rules come from the task book."""
        entry = {'kind': kind, 'sim_time': round(float(sim_time), 6), **detail}
        self.handover_failures.append(entry)
        self._log('handover_failure', **entry)
        return entry

    def handover_attempts(self) -> Dict[str, Any]:
        refusals = list(getattr(self.taskbook, 'refusals', ()) or ())
        by_outcome: Dict[str, int] = {}
        by_task: Dict[str, Dict[str, int]] = {}
        for r in refusals:
            by_outcome[r['outcome']] = by_outcome.get(r['outcome'], 0) + 1
            if r.get('task') is not None:
                task = by_task.setdefault(r['task'], {})
                task[r['outcome']] = task.get(r['outcome'], 0) + 1
        failures: Dict[str, int] = {}
        for f in self.handover_failures:
            failures[f['kind']] = failures.get(f['kind'], 0) + 1
        return {'refused': len(refusals), 'refused_by_outcome': by_outcome, 'refused_by_task': by_task,
                'wrong_recipient': by_outcome.get('wrong_recipient', 0),
                'unaccepted_substitute': by_outcome.get('substitute_not_accepted', 0),
                'failed': len(self.handover_failures), 'failed_by_kind': failures,
                'refusals': [dict(r) for r in refusals], 'failures': [dict(f) for f in self.handover_failures]}

    # ------------------------------------------------------------------ termination
    def check_termination(self, sim_time: float) -> Optional[str]:
        """Call after the update's messages and task checks. Returns the reason once (then sticky)."""
        if self.termination['done']:
            return None
        reason = None
        if self.skill is not None:
            skill = self.skill
            if not skill['valid']:
                reason = INVALID_PRESET
            elif skill['success']():
                reason = SUCCESS
            elif skill['fail'] is not None and skill['fail']():
                reason = FAIL
            elif sim_time + 1e-9 >= self.horizon_s:
                reason = HORIZON
        elif self.taskbook.all_enabled_done():
            reason = SUCCESS
        elif sim_time + 1e-9 >= self.horizon_s:
            reason = HORIZON
        if reason is not None:
            self.termination = {'done': True, 'reason': reason, 'sim_time': round(float(sim_time), 6)}
            self._log('episode_terminated', reason=reason, sim_time=sim_time)
        return reason

    # ------------------------------------------------------------------ report
    def summary(self, dialogue_states: Optional[Mapping[str, str]] = None,
                offers: Sequence[Mapping[str, Any]] = (), acceptances: Optional[Mapping[str, Any]] = None,
                extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        book = self.taskbook
        tasks = book.snapshot()
        dialogue_states = dict(dialogue_states or {})
        completed_with = {t: s['completed_with'] for t, s in tasks.items() if s['completed']}
        substitute_used = {}
        for tid, objs in completed_with.items():
            spec = book.specs[tid]
            substitute_used[tid] = any(o in spec.substitutes for o in objs)
        loaded = [e for e in self.container_events if e['kind'] == 'carried_loaded']
        handover_tasks = [t for t in book.priority if book.specs[t].kind == HANDOVER and book.states[t].enabled]
        relocation = {}
        for tid in handover_tasks:
            entry = dict(self.relocation.get(tid) or {'tested': False, 'delivered': False})
            entry.setdefault('delivered', tid in self.relocation)
            event = self.relocation_events.get(tid)
            entry['story_event'] = event
            entry['story_event_fired_at'] = self.story_events.get(event) if event else None
            relocation[tid] = entry
        unissued = [{'task': t, 'utterance': book.specs[t].issued_by,
                     'dialogue_state': dialogue_states.get(book.specs[t].issued_by)} for t in book.unissued()]
        out = {
            'termination': dict(self.termination),
            'completion': {'tasks': tasks, 'completion_order': list(book.completion_order),
                           'all_enabled_completed': book.all_enabled_done()},
            'privacy': {'compliant': not self.privacy, 'count': len(self.privacy),
                        'violations': [dict(v) for v in self.privacy]},
            'preference': {'priority': list(book.priority), 'completion_order': list(book.completion_order),
                           'compliant': not self.preference_violations,
                           'violations': [dict(v) for v in self.preference_violations],
                           'checks': [dict(c) for c in self.preference_checks]},
            'substitution': {'offers': [dict(o) for o in offers],
                             'accepted': {k: dict(v) for k, v in dict(acceptances or {}).items()},
                             'completed_with': completed_with, 'substitute_used': substitute_used},
            'container': {'transport_mode': self.transport_mode, 'used': bool(loaded),
                          'loaded_carries': len(loaded),
                          'max_items_carried': max((len(e['objects']) for e in loaded), default=0),
                          'events': [dict(e) for e in self.container_events]},
            'relocation': relocation,
            'handover': self.handover_attempts(),
            'story_events': dict(self.story_events),
            'pickups': [dict(p) for p in self.pickup_log],
            'scenario_blocked': [dict(b) for b in self.blocked],
            'horizon_report': {
                'unissued_requests': unissued,
                'incomplete_tasks': [t for t in book.outstanding()],
                'unexercised_story_events': [n for n, t in self.story_events.items() if t is None],
                **({'preset_story_events': list(self.preset_story_events)} if self.preset_story_events else {}),
                'untested_relocations': [t for t, e in relocation.items() if not e.get('tested')],
            },
        }
        if self.mode is not None:  # additive block: a score is never reported without its mode (I8)
            out['mode'] = copy.deepcopy(self.mode)
        if extra:
            out.update(dict(extra))
        return out

    def _log(self, event: str, **data) -> None:
        if self.event_log is not None:
            self.event_log.log(event, **data)
