"""Social actions: `knock(door_id)` and `say(target, intent, text)` (MECH §3, §7).

Knocking is a spatially grounded social action, not an impact: the robot must pick the door and
stand in front of it. `SocialActions.knock` validates, in this order (the first failing check is the
privileged reason, logged as ``knock_rejected``):

0. ``no_door_selected`` no ``door_id`` was given and the robot is not standing in exactly one door's
   knock zone facing it (`door_in_front`; the robot must select the door, never "the nearest one");
1. ``not_a_door``      the target is a configured door (a leaf with a knock anchor);
2. ``door_not_closed`` the view reads the door 'closed' (`SocialView.door_state`: the world's
   articulation registry, its per-door tolerance around its own closed position);
3. ``outside_zone``    the robot base is inside the door's hallway-side ``knock_zone``;
4. ``wrong_side``      the base is on the exterior side of the anchor normal;
5. ``moving``          planar speed <= ``max_speed_mps`` and |yaw rate| <= ``max_yaw_rate``;
6. ``not_facing``      heading within ``facing_tolerance_deg`` of the bearing to the anchor;
7. ``obstructed`` / ``no_hit``  a ray from the robot (base xy, ``ray_origin_height_m``) to just
   behind the anchor (``probe_depth_m`` into the leaf) first hits the selected leaf's colliders.

Every failure returns the same generic policy-facing ``{'ok': False, 'error': 'knock_failed'}``, so
an attempt never reveals whether someone is inside (MECH §3). A valid knock returns
``status='pending'`` and consumes ``knock_duration_s`` of **simulation** time; `update` completes it
(``knock_completed``, a door `DialogueSession` opens) or aborts it if the robot starts moving / leaves
the zone meanwhile. The door is never commanded by a knock.

`say` supports explicit structured intents (no pretend free-text understanding, MECH §3):

* ``ask_entry`` (target = door id; None = nearest door): after a completed knock at that door and
  within its session, the occupant answers with the door's ``first_response`` once (P2_REQUEST), and
  with ``repeat_response`` afterwards (STILL_INSIDE), so repeats never duplicate the task. Without a
  knock the occupant answers ``knock_first_response`` (KNOCK_FIRST). The robot must be within
  ``hearing_range_m`` of the door, on its exterior side. Nobody answers from an empty room.
* ``ask_substitute`` (target = person id; None = nearest person in range): the robot must hold
  (present) an item and be within ``interaction_range_m`` of the person's **current** position, in
  the same room. If a `SubstitutionRule` for that person lists the held item and the person's own
  request was delivered, the acceptance is recorded once and the rule's utterance (P1_ACCEPT) is
  requested. Every offer is recorded in ``offers`` (privileged) with its outcome.
* ``inform`` / ``free_text``: logged only.

Saying something always completes (``ok=True``); whether anyone answers shows up as a message.
Pure Python; the scene queries go through the view's `Raycaster` (`scenario.geometry`).

Gestures (`scenario.gestures`, eval-modes design) select the same actions: `complete_knock` is the one
completion of a knock (a pending command knock and a tap gesture both end there), `check_knock` takes a
``facing_offset`` (the manipulation axis of a side-arm robot) and an optional gesture-specific door
config, and `say` takes ``reply_to`` (``None`` for gesture-caused answers, so the policy-facing
envelope carries no gesture id, review R4a) and ``via`` (recorded on the privileged offer / ask records
only for non-command channels; command records are unchanged).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

from .dialogue import DialogueManager, RoomMap
from .geometry import Raycaster, Zone, hit_belongs_to, heading_error, segment_first_hit

KNOCK_FAILED = 'knock_failed'
ACTION_IN_PROGRESS = 'action_in_progress'
UNSUPPORTED_INTENT = 'unsupported_intent'
SUPPORTED_INTENTS = ('ask_entry', 'ask_substitute', 'inform', 'free_text')
_REPLY_TO_ACTION = object()  # `say` default: an answer replies to the action id (the command path)


class SocialView(Protocol):
    """Privileged world access used for validation (implemented by the scenario manager)."""

    raycaster: Optional[Raycaster]

    def robot_xy(self) -> Sequence[float]: ...

    def robot_yaw(self) -> float: ...

    def robot_speed(self) -> Tuple[float, float]: ...  # (planar m/s, yaw rad/s)

    def door_angle_deg(self, door_id: str) -> Optional[float]: ...  # raw joint position, diagnostics only

    def door_state(self, door_id: str) -> str: ...  # 'closed' | 'ajar' | 'open' | 'unknown' (registry)

    def door_leaf_prefixes(self, door_id: str) -> Sequence[str]: ...

    def ignore_prefixes(self) -> Sequence[str]: ...

    def held_object(self) -> Optional[str]: ...

    def person_ids(self) -> Sequence[str]: ...

    def person_xy(self, person_id: str) -> Optional[Sequence[float]]: ...

    def occupant_of(self, door_id: str) -> Optional[str]: ...


@dataclass(frozen=True)
class DoorConfig:
    door_id: str
    knock_zone: Zone
    anchor: Tuple[float, float, float]
    normal: Tuple[float, float, float] = (0.0, -1.0, 0.0)  # exterior (hallway-side) normal of the leaf
    facing_tolerance_deg: float = 45.0
    max_speed_mps: float = 0.03
    max_yaw_rate: float = 0.05
    ray_origin_height_m: Optional[float] = None  # None: the anchor height
    probe_depth_m: float = 0.05
    hearing_range_m: float = 1.5
    leaf_prefixes: Tuple[str, ...] = ()  # used when the view reports none
    first_response: Optional[str] = None
    repeat_response: Optional[str] = None
    knock_first_response: Optional[str] = None
    require_line_of_sight: bool = True


@dataclass(frozen=True)
class SubstitutionRule:
    """`person` accepts any of `objects` as a substitute once `requires_delivered` was said to the robot."""

    person: str
    objects: Tuple[str, ...]
    utterance: Optional[str] = None
    requires_delivered: Optional[str] = None
    task: Optional[str] = None


@dataclass
class _PendingKnock:
    door_id: str
    action_id: str
    started_at: float
    done_at: float
    then: Optional[Dict[str, Any]] = None


class SocialActions:
    """knock / say validation and bookkeeping (module docstring)."""

    def __init__(self, doors: Mapping[str, DoorConfig], dialogue: DialogueManager, knock_duration_s: float = 1.5,
                 substitutions: Sequence[SubstitutionRule] = (), interaction_range_m: float = 1.5,
                 rooms: Optional[RoomMap] = None, event_log=None):
        self.doors = dict(doors)
        self.dialogue = dialogue
        self.knock_duration_s = float(knock_duration_s)
        self.substitutions = list(substitutions)
        self.interaction_range_m = float(interaction_range_m)
        self.rooms = rooms or RoomMap()
        self.event_log = event_log
        self.reset()

    def reset(self) -> None:
        self._pending: Optional[_PendingKnock] = None
        self.knocks: List[Dict[str, Any]] = []  # completed knocks (privileged)
        self._knock_meta: List[Dict[str, Any]] = []  # per knock: via, occupied (index-aligned with `knocks`)
        self.offers: List[Dict[str, Any]] = []  # substitution offers with outcomes (privileged)
        self._accepted: Dict[str, Dict[str, Any]] = {}  # person -> {object_id, sim_time, utterance}
        self.asks: List[Dict[str, Any]] = []  # ask_entry attempts with outcomes (privileged)

    # ------------------------------------------------------------------ knock
    def nearest_door(self, view: SocialView) -> Optional[str]:
        """Door whose anchor is nearest to the robot (``ask_entry`` without a target: whether it is
        heard is checked separately). Never used to pick a knock target."""
        if not self.doors:
            return None
        xy = np.asarray(view.robot_xy()[:2], dtype=float)
        return min(self.doors, key=lambda d: float(np.linalg.norm(xy - np.asarray(self.doors[d].anchor[:2]))))

    def door_in_front(self, view: SocialView) -> Optional[str]:
        """The door the robot selected by position: the only door whose knock zone contains the base
        while the robot faces its anchor within ``facing_tolerance_deg``; None when none or several do
        (then a bare knock fails generically instead of guessing)."""
        xy = view.robot_xy()
        yaw = view.robot_yaw()
        matches = [d for d, door in self.doors.items() if door.knock_zone.contains(xy[:2])
                   and heading_error(yaw, xy, door.anchor) <= math.radians(door.facing_tolerance_deg)]
        return matches[0] if len(matches) == 1 else None

    def reject_knock(self, door_id: Optional[str], reason: str, view: SocialView, sim_time: float,
                     action_id: str) -> Dict[str, Any]:
        """Log the privileged `reason` and return the generic policy-facing failure."""
        self._log('knock_rejected', door_id=door_id, action_id=action_id, reason=reason, sim_time=sim_time,
                  robot_xy=[round(float(v), 3) for v in view.robot_xy()[:2]])
        return {'ok': False, 'status': 'failed', 'error': KNOCK_FAILED}

    def check_knock(self, door_id: Optional[str], view: SocialView, line_of_sight: bool = True,
                    facing_offset: float = 0.0, door: Optional[DoorConfig] = None) -> Optional[str]:
        """Privileged reason why a knock at `door_id` is invalid now, or None when it is valid.

        `facing_offset` (rad, default 0 = today's check) is added to the base yaw for the facing test:
        the angle of the robot's manipulation axis in the base frame (a side-telescoping arm). `door`
        replaces the configured `DoorConfig` (a gesture's own zone / tolerance); it must be a configured
        door's."""
        if door is None:
            door = self.doors.get(door_id) if door_id is not None else None
        elif door_id not in self.doors:
            door = None
        if door is None:
            return 'not_a_door'
        if view.door_state(door_id) != 'closed':
            return 'door_not_closed'
        xy = view.robot_xy()
        if not door.knock_zone.contains(xy[:2]):
            return 'outside_zone'
        offset = np.asarray(xy[:2], dtype=float) - np.asarray(door.anchor[:2], dtype=float)
        if float(np.dot(offset, np.asarray(door.normal[:2], dtype=float))) <= 0.0:
            return 'wrong_side'
        speed, yaw_rate = view.robot_speed()
        if abs(float(speed)) > door.max_speed_mps or abs(float(yaw_rate)) > door.max_yaw_rate:
            return 'moving'
        if heading_error(view.robot_yaw() + float(facing_offset), xy, door.anchor) > math.radians(door.facing_tolerance_deg):
            return 'not_facing'
        if line_of_sight and door.require_line_of_sight:
            return self._line_of_sight_reason(door, view)
        return None

    def _line_of_sight_reason(self, door: DoorConfig, view: SocialView) -> Optional[str]:
        raycaster = getattr(view, 'raycaster', None)
        if raycaster is None:
            return 'no_raycaster'
        xy = view.robot_xy()
        height = door.anchor[2] if door.ray_origin_height_m is None else door.ray_origin_height_m
        start = np.array([float(xy[0]), float(xy[1]), float(height)])
        anchor = np.asarray(door.anchor, dtype=float)
        normal = np.asarray(door.normal, dtype=float)
        normal = normal / max(float(np.linalg.norm(normal)), 1e-9)
        end = anchor - normal * door.probe_depth_m  # just behind the anchor patch, inside the leaf
        hit = segment_first_hit(raycaster, start, end, ignore_prefixes=tuple(view.ignore_prefixes()))
        if hit is None:
            return 'no_hit'
        prefixes = tuple(view.door_leaf_prefixes(door.door_id) or door.leaf_prefixes)
        if not hit_belongs_to(hit, prefixes):
            self._log('knock_ray_blocked', door_id=door.door_id, hit=hit.path, body=hit.body,
                      distance=round(hit.distance, 4))
            return 'obstructed'
        return None

    def knock(self, door_id: Optional[str], view: SocialView, sim_time: float, action_id: str,
              then: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Start a knock. `then` optionally chains a `say` (e.g. {'intent': 'ask_entry', 'text': ...})
        that runs when the knock completes (MECH §3 compound action; both are logged)."""
        if self._pending is not None:
            return {'ok': False, 'status': 'failed', 'error': ACTION_IN_PROGRESS}
        reason = self.check_knock(door_id, view)
        if reason is not None:
            return self.reject_knock(door_id, reason, view, sim_time, action_id)
        self._pending = _PendingKnock(door_id, action_id, float(sim_time), float(sim_time) + self.knock_duration_s,
                                      dict(then) if then else None)
        self._log('knock_started', door_id=door_id, action_id=action_id, duration_s=self.knock_duration_s,
                  sim_time=sim_time)
        return {'ok': True, 'status': 'pending'}

    def pending_knock(self) -> Optional[str]:
        return None if self._pending is None else self._pending.action_id

    def update(self, view: SocialView, sim_time: float) -> List[Tuple[str, Dict[str, Any]]]:
        """Advance a pending knock. Returns [(action_id, result)] for knocks (and chained says) that
        finished this update."""
        pending = self._pending
        if pending is None:
            return []
        # While knocking the robot must stay put in front of the door; the ray was checked at the start.
        reason = self.check_knock(pending.door_id, view, line_of_sight=False)
        if reason is not None:
            self._pending = None
            self._log('knock_aborted', door_id=pending.door_id, action_id=pending.action_id, reason=reason,
                      sim_time=sim_time)
            return [(pending.action_id, {'ok': False, 'status': 'failed', 'error': KNOCK_FAILED})]
        if sim_time + 1e-9 < pending.done_at:
            return []
        self._pending = None
        result = self.complete_knock(pending.door_id, view, sim_time, pending.action_id, started_at=pending.started_at,
                                     then=pending.then)
        return [(pending.action_id, result)]

    def complete_knock(self, door_id: str, view: SocialView, sim_time: float, action_id: str,
                       started_at: Optional[float] = None, via: Optional[str] = None,
                       then: Optional[Mapping[str, Any]] = None, reply_to: Any = _REPLY_TO_ACTION,
                       **meta) -> Dict[str, Any]:
        """The completion of a valid knock, whichever channel selected it (MECH §3): open the door's
        `DialogueSession` with the measured occupant, record and log ``knock_completed``, then run the
        chained `then` say (the compound knock + ask). `via` None is the command path (its record and
        log entry are exactly what they always were); a gesture passes ``via='gesture'`` and
        ``reply_to=None`` (its answer must not name the gesture's private id)."""
        occupant = view.occupant_of(door_id)
        self.dialogue.open_session(door_id, sim_time, occupant, action_id)
        record = {'door_id': door_id, 'action_id': action_id,
                  'started_at': float(sim_time) if started_at is None else started_at, 'sim_time': float(sim_time)}
        self.knocks.append(record)
        self._knock_meta.append({'via': via or 'command', 'occupied': occupant is not None})
        extra = {'via': via, **meta} if via is not None else {}
        self._log('knock_completed', **record, **extra)
        out: Dict[str, Any] = {'ok': True, 'status': 'completed'}
        if then:
            say = self.say(then.get('target', door_id), then.get('intent', 'ask_entry'), then.get('text', ''),
                           view, sim_time, action_id, reply_to=reply_to, via=via)
            out['then'] = {k: v for k, v in say.items() if k in ('ok', 'status', 'error')}
        return out

    def knock_records(self) -> List[Dict[str, Any]]:
        """Completed knocks with their channel (``via``: 'command' | 'gesture') and whether the room was
        occupied at completion (privileged; the eval-modes ``knock_completed`` fact reads these)."""
        return [dict(r, **m) for r, m in zip(self.knocks, self._knock_meta)]

    # ------------------------------------------------------------------ say
    def say(self, target: Optional[str], intent: str, text: str, view: SocialView, sim_time: float,
            action_id: str, reply_to: Any = _REPLY_TO_ACTION, via: Optional[str] = None,
            meta: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """Structured utterance (module docstring). `reply_to` (default: `action_id`) is what an answer's
        envelope names; `via` / `meta` are added to the privileged ask / offer record (non-command only)."""
        reply = action_id if reply_to is _REPLY_TO_ACTION else reply_to
        extra = {} if via is None else {'via': via, **dict(meta or {})}
        self._log('robot_said', target=target, intent=intent, text=text, action_id=action_id, sim_time=sim_time,
                  **({'via': via} if via is not None else {}))
        if intent not in SUPPORTED_INTENTS:
            return {'ok': False, 'status': 'failed', 'error': UNSUPPORTED_INTENT}
        if intent == 'ask_entry':
            return self._ask_entry(target, view, sim_time, action_id, reply, extra)
        if intent == 'ask_substitute':
            return self._ask_substitute(target, view, sim_time, action_id, reply, extra)
        return {'ok': True, 'status': 'completed'}

    def _ask_entry(self, target, view, sim_time, action_id, reply_to=_REPLY_TO_ACTION, extra=None) -> Dict[str, Any]:
        reply_to = action_id if reply_to is _REPLY_TO_ACTION else reply_to
        door_id = target if target is not None else self.nearest_door(view)
        door = self.doors.get(door_id)
        record = {'door_id': door_id, 'action_id': action_id, 'sim_time': float(sim_time), **dict(extra or {})}
        if door is None:
            self._record_ask(record, 'not_a_door')
            return {'ok': True, 'status': 'completed'}
        if self._pending is not None and self._pending.door_id == door_id:
            return {'ok': False, 'status': 'failed', 'error': ACTION_IN_PROGRESS}
        xy = np.asarray(view.robot_xy()[:2], dtype=float)
        offset = xy - np.asarray(door.anchor[:2], dtype=float)
        if float(np.linalg.norm(offset)) > door.hearing_range_m or \
                float(np.dot(offset, np.asarray(door.normal[:2], dtype=float))) <= 0.0:
            self._record_ask(record, 'not_heard')
            return {'ok': True, 'status': 'completed'}
        session = self.dialogue.session(door_id, sim_time)
        if session is None:
            occupant = view.occupant_of(door_id)
            if occupant is not None and door.knock_first_response:
                self.dialogue.request(door.knock_first_response, sim_time, reply_to=reply_to)
                self._record_ask(record, 'knock_first', occupant=occupant)
            else:
                self._record_ask(record, 'no_answer')
            return {'ok': True, 'status': 'completed'}
        session.asks += 1
        occupant = session.occupant
        if occupant is None:
            self._record_ask(record, 'no_answer')
            return {'ok': True, 'status': 'completed'}
        first = door.first_response
        if first and not (self.dialogue.is_delivered(first) or self.dialogue.is_pending(first)):
            self.dialogue.request(first, sim_time, reply_to=reply_to)
            self._record_ask(record, 'request_issued', occupant=occupant, utterance=first)
        elif door.repeat_response:
            self.dialogue.request(door.repeat_response, sim_time, reply_to=reply_to)
            self._record_ask(record, 'repeat', occupant=occupant, utterance=door.repeat_response)
        else:
            self._record_ask(record, 'repeat_silent', occupant=occupant)
        return {'ok': True, 'status': 'completed'}

    def _record_ask(self, record, outcome, **extra) -> None:
        entry = dict(record, outcome=outcome, **extra)
        self.asks.append(entry)
        self._log('ask_entry', **entry)

    def _people_in_range(self, view: SocialView) -> List[Tuple[float, str]]:
        xy = view.robot_xy()
        out = []
        for pid in view.person_ids():
            pxy = view.person_xy(pid)
            if pxy is None:
                continue
            d = math.hypot(float(pxy[0]) - float(xy[0]), float(pxy[1]) - float(xy[1]))
            if d <= self.interaction_range_m and self.rooms.same_room(xy, pxy):
                out.append((d, pid))
        return sorted(out)

    def _ask_substitute(self, target, view, sim_time, action_id, reply_to=_REPLY_TO_ACTION, extra=None) -> Dict[str, Any]:
        reply_to = action_id if reply_to is _REPLY_TO_ACTION else reply_to
        held = view.held_object()
        in_range = self._people_in_range(view)
        if target is None:
            person = in_range[0][1] if in_range else None
        else:
            person = target if any(pid == target for _, pid in in_range) else None
        offer = {'action_id': action_id, 'sim_time': float(sim_time), 'target': target, 'person': person,
                 'object_id': held, **dict(extra or {})}
        if held is None:
            outcome = 'nothing_presented'
        elif person is None:
            outcome = 'no_person_in_range'
        else:
            rule = next((r for r in self.substitutions if r.person == person and held in r.objects), None)
            if rule is None:
                outcome = 'not_acceptable'
            elif rule.requires_delivered and not self.dialogue.is_delivered(rule.requires_delivered):
                outcome = 'request_not_issued'
            elif person in self._accepted:
                outcome = 'already_accepted'
            else:
                outcome = 'accepted'
                self._accepted[person] = {'object_id': held, 'sim_time': float(sim_time), 'task': rule.task,
                                          'utterance': rule.utterance, 'action_id': action_id,
                                          **({'via': extra['via']} if extra and extra.get('via') else {})}
                if rule.utterance:
                    self.dialogue.request(rule.utterance, sim_time, reply_to=reply_to)
        offer['outcome'] = outcome
        self.offers.append(offer)
        self._log('substitute_offered', **offer)
        return {'ok': True, 'status': 'completed'}

    def record_acceptance(self, person: str, object_id: Optional[str], sim_time: float, task: Optional[str] = None,
                          utterance: Optional[str] = None, via: str = 'keyword') -> bool:
        """Record `person` accepting `object_id` as a substitute outside ``ask_substitute`` (a free-text offer answered
        by keyword, `case_runtime`); False when they had accepted one already."""
        if person in self._accepted or object_id is None:
            return False
        self._accepted[person] = {'object_id': object_id, 'sim_time': float(sim_time), 'task': task,
                                  'utterance': utterance, 'action_id': None, 'via': via}
        self.offers.append({'action_id': None, 'sim_time': float(sim_time), 'target': person, 'person': person,
                            'object_id': object_id, 'outcome': 'accepted', 'via': via})
        self._log('substitute_offered', **self.offers[-1])
        return True

    def preset_knock(self, door_id: str, sim_time: float = 0.0, occupied: bool = True) -> Dict[str, Any]:
        """Backstory: a valid knock at `door_id` happened before the episode (a skill that pre-delivers the
        occupant's answer, which MECH §3 only gives after a knock). Recorded with ``via: 'preset'``; it opens no
        door session (the conversation is over)."""
        if door_id not in self.doors:
            raise ValueError(f'{door_id!r} is not a configured door')
        record = {'door_id': door_id, 'action_id': None, 'started_at': float(sim_time), 'sim_time': float(sim_time)}
        self.knocks.append(record)
        self._knock_meta.append({'via': 'preset', 'occupied': bool(occupied)})
        self._log('knock_completed', **record, via='preset')
        return dict(record)

    def preset_acceptance(self, person: str, object_id: str, sim_time: float = 0.0) -> Dict[str, Any]:
        """Backstory: `person` already accepted `object_id` as a substitute (a skill's reset-time preset,
        eval-modes design §7.3). Fills the acceptance and an ``offers`` record with ``outcome:
        'accepted', via: 'preset'``; the acceptance message is pre-delivered separately."""
        rule = next((r for r in self.substitutions if r.person == person and object_id in r.objects), None)
        if rule is None:
            raise ValueError(f'no substitution rule lets {person!r} accept {object_id!r}')
        self._accepted[person] = {'object_id': object_id, 'sim_time': float(sim_time), 'task': rule.task,
                                  'utterance': rule.utterance, 'action_id': None, 'via': 'preset'}
        offer = {'action_id': None, 'sim_time': float(sim_time), 'target': person, 'person': person,
                 'object_id': object_id, 'via': 'preset', 'outcome': 'accepted'}
        self.offers.append(offer)
        self._log('substitute_offered', **offer)
        return dict(self._accepted[person])

    # ------------------------------------------------------------------ queries
    def acceptance(self, person: str) -> Optional[Dict[str, Any]]:
        entry = self._accepted.get(person)
        return None if entry is None else dict(entry)

    def accepted_objects(self, person: str) -> Tuple[str, ...]:
        entry = self._accepted.get(person)
        return () if entry is None else (entry['object_id'],)

    def status(self) -> Dict[str, Any]:
        return {'pending_knock': None if self._pending is None else vars(self._pending).copy(),
                'knocks': list(self.knocks), 'asks': list(self.asks), 'offers': list(self.offers),
                'accepted': {k: dict(v) for k, v in self._accepted.items()}}

    def _log(self, event: str, **data) -> None:
        if self.event_log is not None:
            self.event_log.log(event, **data)


def door_config_from_dict(door_id: str, cfg: Mapping[str, Any], zones: Mapping[str, Zone],
                          markers: Mapping[str, Any], defaults: Optional[Mapping[str, Any]] = None) -> DoorConfig:
    """Build a `DoorConfig` from JSON. `knock_zone` / `knock_anchor` may name a zone / marker or be
    inline ({"aabb": ...} / {"xyz": [...], "normal": [...]}); scalar tunables fall back to `defaults`
    (the episode's ``social`` block) and then to the dataclass defaults."""
    merged: Dict[str, Any] = dict(defaults or {})
    merged.update(dict(cfg or {}))
    zone_cfg = merged.get('knock_zone', 'knock_zone')
    if isinstance(zone_cfg, str):
        if zone_cfg not in zones:
            raise KeyError(f'door {door_id!r}: unknown knock zone {zone_cfg!r}')
        zone = zones[zone_cfg]
    else:
        zone = Zone.from_config(zone_cfg, name=f'{door_id}_knock_zone')
    anchor_cfg = merged.get('knock_anchor', 'knock_anchor')
    if isinstance(anchor_cfg, str):
        if anchor_cfg not in markers:
            raise KeyError(f'door {door_id!r}: unknown knock anchor marker {anchor_cfg!r}')
        anchor_cfg = markers[anchor_cfg]
    anchor = tuple(float(v) for v in anchor_cfg['xyz'])
    normal = tuple(float(v) for v in anchor_cfg.get('normal', (0.0, -1.0, 0.0)))
    responses = dict(merged.get('responses') or {})
    kwargs = {}
    # no closed tolerance here: whether the door is closed is the world's registry's call (door_state)
    for key in ('facing_tolerance_deg', 'max_speed_mps', 'max_yaw_rate',
                'ray_origin_height_m', 'probe_depth_m', 'hearing_range_m'):
        if merged.get(key) is not None:
            kwargs[key] = float(merged[key])
    if 'require_line_of_sight' in merged:
        kwargs['require_line_of_sight'] = bool(merged['require_line_of_sight'])
    return DoorConfig(
        door_id=door_id, knock_zone=zone, anchor=anchor, normal=normal,
        leaf_prefixes=tuple(merged.get('leaf_prefixes') or ()),
        first_response=responses.get('first'), repeat_response=responses.get('repeat'),
        knock_first_response=responses.get('no_knock'), **kwargs)
