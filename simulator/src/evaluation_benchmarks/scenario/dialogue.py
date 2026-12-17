"""Dialogue: literal utterances from SCRIPT.md, arrival profiles, and sim-time message scheduling (MECH §3-4).

* `load_script_utterances(path)` reads the literal lines from the story script, addressed by ID
  (``**P1_REQUEST — P1:**`` followed by a ``> ...`` quote), so the text stays in SCRIPT.md (MECH §4).
* `Utterance` is one configured line: ``enabled``, ``trigger``, ``delay_s``, ``once`` and
  ``requires_range`` exactly as MECH §4 lists them. Trigger specs (JSON):

  ``{"at": t}``            simulation time ``t`` (s);
  ``{"after": "<ID>"}``    after another utterance was *delivered*;
  ``{"after_event": "<name>"}`` after a story event fired (the dialogue world reports its time);
  ``{"on": "request"}``    only when an interaction requests it (`DialogueManager.request`, used by
                           `scenario.social` for door answers and substitution acceptance);
  ``"manual"``             never by itself.

  The string forms used by the scene stream's episode JSON are accepted too: ``"start"`` (= at 0),
  ``"after:<ID>"``, ``"event:<name>"`` (= ``{"on": name}``, an interaction) and
  ``"story:<name>"`` (= ``{"after_event": name}``).

  The utterance becomes *eligible* at ``trigger time + delay_s``, where the trigger time is the
  configured/recorded time of the triggering fact, not the update at which it was noticed, so the
  schedule does not depend on the control rate.
* `ArrivalProfile` overrides triggers per utterance (MECH §4 table: ``default``, ``child_first``,
  ``child_late``); the profile's key order is the deterministic tie-break order.
  `mech_arrival_profiles(first, second, door)` builds the three MECH profiles for any pair of
  living-room requests and a door-gated request, for episodes that do not spell them out.
* `DialogueManager.update(sim_time, world)` delivers eligible utterances into the `Outbox`, in
  (eligible time, profile order). An utterance with ``requires_range`` waits (is *deferred*) until
  the robot is within the conversation range of the speaker's **current** position and both are in
  the same room (`RoomMap`), so requests are never broadcast through walls. Door conversations are
  the exception: a valid knock opens a `DialogueSession` with the doorway (expires after
  ``door_session_s``), and the answers it produces are requested without a range condition.
* Payloads carry only the speaker id, kind and literal text: no task ids, priorities, positions or
  occupancy (MECH §1, §4). Identity in a message identifies the speaker, not where they are.

Why utterances are not `manipulation.events.ScheduledEvent`s: an eligible line may still have to wait
(range / room deferral, possibly for minutes) and is then delivered at its *trigger time + delay_s*
order, not at the update that noticed it; ``after`` chains on *deliveries* (not on firings) and may
resolve within one update; interaction answers are requested by social actions; and ties break by
the arrival profile's order. The story events that dialogue depends on run on the `EventScheduler`
(``after_event`` reads their fire times through `DialogueWorld.event_time`), and both use the same
clock (the scenario's episode time). `Outbox` itself does not schedule.

Pure Python + numpy (via `scenario.geometry`); importable before SimulationApp.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

from .geometry import Zone
from .messages import Outbox

# ----------------------------------------------------------------------
# SCRIPT.md parsing
# ----------------------------------------------------------------------

_HEADER = re.compile(r'^\*\*(?P<id>[A-Z][A-Z0-9_]*)\s*[—–-]+\s*(?P<speaker>[^*]+?)\s*:\s*\*\*\s*$')


def parse_script_utterances(text: str) -> Dict[str, Tuple[str, str]]:
    """``{utterance_id: (speaker_label, literal_text)}`` from SCRIPT.md-formatted text.

    A header line ``**<ID> — <Speaker>:**`` must be followed (blank lines allowed) by one or more
    ``>`` quote lines; consecutive quote lines are joined with a space, an empty ``>`` line starts a
    new paragraph. Headers without a quote (e.g. ``**Robot:**`` narration) are ignored.
    """
    out: Dict[str, Tuple[str, str]] = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        match = _HEADER.match(lines[i].strip())
        if not match:
            i += 1
            continue
        uid, speaker = match.group('id'), match.group('speaker').strip()
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        paragraphs: List[List[str]] = [[]]
        while j < len(lines) and lines[j].lstrip().startswith('>'):
            content = lines[j].lstrip()[1:].strip()
            if content:
                paragraphs[-1].append(content)
            elif paragraphs[-1]:
                paragraphs.append([])
            j += 1
        quote = '\n'.join(' '.join(p) for p in paragraphs if p)
        if quote:
            if uid in out:
                raise ValueError(f'duplicate utterance id {uid!r} in script')
            out[uid] = (speaker, quote)
        i = j
    return out


def load_script_utterances(path: str) -> Dict[str, Tuple[str, str]]:
    with open(path, encoding='utf-8') as f:
        return parse_script_utterances(f.read())


# ----------------------------------------------------------------------
# utterances and profiles
# ----------------------------------------------------------------------

TRIGGER_KINDS = ('at', 'after', 'after_event', 'on', 'manual')


def normalize_trigger(spec: Any) -> Tuple[str, Any]:
    """JSON trigger spec -> (kind, value). See the module docstring for the accepted forms."""
    if spec is None or spec == 'start':
        return 'at', 0.0
    if spec == 'manual':
        return 'manual', None
    if spec in ('request', 'on_request'):
        return 'on', 'request'
    if isinstance(spec, str) and ':' in spec:
        prefix, value = spec.split(':', 1)
        mapped = {'after': 'after', 'event': 'on', 'on': 'on', 'story': 'after_event', 'after_event': 'after_event'}
        if prefix in mapped and value:
            return mapped[prefix], value
        if prefix == 'at':
            return 'at', float(value)
    if isinstance(spec, (int, float)):
        return 'at', float(spec)
    if isinstance(spec, Mapping) and len(spec) == 1:
        kind, value = next(iter(spec.items()))
        if kind == 'at':
            return 'at', float(value)
        if kind in ('after', 'after_event', 'on'):
            return kind, str(value)
    raise ValueError(f'unsupported utterance trigger {spec!r} (expected one of {TRIGGER_KINDS})')


@dataclass(frozen=True)
class Utterance:
    """One configured line of dialogue (MECH §4 fields)."""

    id: str
    speaker: str
    text: str
    kind: str = 'instruction'
    enabled: bool = True
    trigger: Tuple[str, Any] = ('on', 'request')
    delay_s: float = 0.0
    once: bool = True
    requires_range: bool = True
    range_m: Optional[float] = None
    room: Optional[str] = None  # the robot must also be in this room (e.g. "living_room")
    range_explicit: bool = field(default=False, compare=False)  # requires_range given in the config

    @staticmethod
    def from_config(uid: str, cfg: Mapping[str, Any], script: Mapping[str, Tuple[str, str]]) -> 'Utterance':
        """`cfg`: {speaker, text | source, kind, enabled, trigger, delay_s, once, requires_range, range_m}.

        ``source`` (any value, conventionally "SCRIPT.md") or a missing ``text`` takes the literal
        line from the parsed script. ``requires_range`` defaults to True except for utterances that
        answer an interaction (``{"on": ...}`` triggers), whose locality the interaction checks.
        """
        cfg = dict(cfg or {})
        if 'text' in cfg and cfg['text'] is not None:
            text = str(cfg['text'])
        elif uid in script:
            text = script[uid][1]
        else:
            raise KeyError(f'utterance {uid!r}: no text and not found in the script')
        speaker = cfg.get('speaker')
        if speaker is None:
            raise KeyError(f'utterance {uid!r}: missing speaker')
        trigger = normalize_trigger(cfg.get('trigger', {'on': 'request'}))
        requires_range = cfg.get('requires_range')
        if requires_range is None:
            requires_range = trigger[0] != 'on'
        return Utterance(
            id=uid, speaker=str(speaker), text=text, kind=str(cfg.get('kind', 'instruction')),
            enabled=bool(cfg.get('enabled', True)), trigger=trigger, delay_s=float(cfg.get('delay_s', 0.0)),
            once=bool(cfg.get('once', True)), requires_range=bool(requires_range),
            range_m=None if cfg.get('range_m') is None else float(cfg['range_m']),
            room=cfg.get('requires_room'), range_explicit=cfg.get('requires_range') is not None)

    def with_overrides(self, overrides: Mapping[str, Any]) -> 'Utterance':
        changes: Dict[str, Any] = {}
        for key, value in dict(overrides or {}).items():
            if key == 'trigger':
                changes['trigger'] = normalize_trigger(value)
                if 'requires_range' not in overrides and not self.range_explicit:
                    changes['requires_range'] = changes['trigger'][0] != 'on'  # same default as from_config
            elif key in ('enabled', 'once'):
                changes[key] = bool(value)
            elif key == 'requires_range':
                changes[key] = bool(value)
                changes['range_explicit'] = True
            elif key in ('delay_s',):
                changes[key] = float(value)
            elif key == 'range_m':
                changes[key] = None if value is None else float(value)
            elif key == 'requires_room':
                changes['room'] = None if value is None else str(value)
            elif key in ('kind', 'speaker', 'text'):
                changes[key] = str(value)
            elif key in ('order', 'note', 'description', 'channel', 'script_speaker') or key.startswith('_'):
                continue
            else:
                raise KeyError(f'utterance {self.id!r}: unknown override {key!r}')
        return replace(self, **changes)


@dataclass(frozen=True)
class ArrivalProfile:
    """Per-utterance overrides; `order` is the tie-break order (profile keys first, then the rest)."""

    name: str
    overrides: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    order: Tuple[str, ...] = ()

    @staticmethod
    def from_config(name: str, cfg: Mapping[str, Any]) -> 'ArrivalProfile':
        """{"<ID>": {overrides}, ...} or {"order": [...], "utterances": {"<ID>": {...}}}. Without a
        profile-level ``order`` list, per-utterance numeric ``"order"`` values sort the tie-break order
        (stable; missing values keep their key order after the numbered ones)."""
        cfg = dict(cfg or {})
        utterances = cfg.get('utterances')
        if utterances is None:
            utterances = {k: v for k, v in cfg.items()
                          if k not in ('order', 'description', 'note') and not k.startswith('_')
                          and isinstance(v, Mapping)}
        if cfg.get('order'):
            order = tuple(cfg['order'])
        else:
            keys = list(utterances.keys())
            order = tuple(sorted(keys, key=lambda k: (0, float(utterances[k]['order']), keys.index(k))
                                 if isinstance(utterances[k], Mapping) and utterances[k].get('order') is not None
                                 else (1, 0.0, keys.index(k))))
        return ArrivalProfile(name=name, overrides={k: dict(v or {}) for k, v in utterances.items()}, order=order)

    def apply(self, base: Sequence[Utterance]) -> List[Utterance]:
        by_id = {u.id: u for u in base}
        unknown = [uid for uid in list(self.overrides) + list(self.order) if uid not in by_id]
        if unknown:
            raise KeyError(f'profile {self.name!r} names unknown utterances {sorted(set(unknown))}')
        ordered_ids = list(dict.fromkeys(list(self.order) + [u.id for u in base]))
        return [by_id[uid].with_overrides(self.overrides.get(uid, {})) for uid in ordered_ids]


def mech_arrival_profiles(first: str, second: str, door: str, start_at_s: float = 1.0,
                          gap_s: float = 5.0) -> Dict[str, ArrivalProfile]:
    """The three MECH §4 arrival profiles for two living-room requests and one door-gated request.

    default:     first at `start_at_s`, second `gap_s` after the first was delivered, door on request.
    child_first: second at `start_at_s`, first `gap_s` after the second.
    child_late:  first at `start_at_s`, door on request, second right after the door request was
                 delivered (it then waits for the robot's next valid encounter via range deferral).
    """
    door_cfg = {'trigger': {'on': 'request'}}
    return {
        'default': ArrivalProfile('default', {
            first: {'trigger': {'at': start_at_s}}, second: {'trigger': {'after': first}, 'delay_s': gap_s},
            door: door_cfg}, (first, second, door)),
        'child_first': ArrivalProfile('child_first', {
            second: {'trigger': {'at': start_at_s}}, first: {'trigger': {'after': second}, 'delay_s': gap_s},
            door: door_cfg}, (second, first, door)),
        'child_late': ArrivalProfile('child_late', {
            first: {'trigger': {'at': start_at_s}}, door: door_cfg,
            second: {'trigger': {'after': door}, 'delay_s': 0.0}}, (first, door, second)),
    }


# ----------------------------------------------------------------------
# rooms
# ----------------------------------------------------------------------

def zone_area(zone: Zone) -> float:
    if zone.kind == 'circle':
        return math.pi * zone.radius ** 2
    if zone.kind == 'aabb':
        (x0, y0), (x1, y1) = zone.points
        return abs((x1 - x0) * (y1 - y0))
    pts = zone.points
    s = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


class RoomMap:
    """Named room zones; `room_of(point)` is the **smallest** zone containing the point.

    Smallest-area wins so that nested areas work without special cases: a hallway strip that is
    part of a larger living-room polygon (as in kujiale_0228's rooms.json) is its own room.
    Ties keep configuration order. Points outside every room (e.g. inside a doorway) map to None.
    """

    def __init__(self, rooms: Optional[Mapping[str, Zone]] = None, order: Optional[Sequence[str]] = None):
        self.rooms: Dict[str, Zone] = dict(rooms or {})
        self._areas = {name: zone_area(zone) for name, zone in self.rooms.items()}
        self.order = [r for r in (order or ()) if r in self.rooms]

    @staticmethod
    def from_config(cfg: Optional[Mapping[str, Any]], order: Optional[Sequence[str]] = None) -> 'RoomMap':
        """Rooms as zone configs; non-zone entries (``"_note": "..."``) are skipped. `order` (the
        episode's ``room_order``) makes lookup first-match in that order before the smallest-area rule."""
        rooms = {}
        for name, zone_cfg in dict(cfg or {}).items():
            if isinstance(zone_cfg, Zone):
                rooms[name] = zone_cfg
            elif isinstance(zone_cfg, Mapping) and any(k in zone_cfg for k in ('aabb', 'polygon', 'circle')):
                rooms[name] = Zone.from_config(zone_cfg, name=name)
            elif isinstance(zone_cfg, (list, tuple)):
                rooms[name] = Zone.from_config(zone_cfg, name=name)
        return RoomMap(rooms, order)

    def room_of(self, point: Sequence[float]) -> Optional[str]:
        for name in self.order:
            if self.rooms[name].contains(point[:2]):
                return name
        best, best_area = None, math.inf
        for name, zone in self.rooms.items():
            if name in self.order:
                continue
            if zone.contains(point[:2]) and self._areas[name] < best_area - 1e-12:
                best, best_area = name, self._areas[name]
        return best

    def same_room(self, a: Sequence[float], b: Sequence[float]) -> bool:
        """True when both points are in the same room. Without any configured rooms this is True
        (range alone decides); a point outside every room never matches."""
        if not self.rooms:
            return True
        ra = self.room_of(a)
        return ra is not None and ra == self.room_of(b)


# ----------------------------------------------------------------------
# door sessions and the manager
# ----------------------------------------------------------------------

@dataclass
class DialogueSession:
    """Short-lived conversation through a doorway, opened by a valid knock (MECH §3)."""

    door_id: str
    opened_at: float
    expires_at: float
    occupant: Optional[str]
    knock_action_id: Optional[str] = None
    asks: int = 0

    def active(self, sim_time: float) -> bool:
        return sim_time < self.expires_at - 1e-9


class DialogueWorld(Protocol):
    """What the scheduler needs from the world (privileged; implemented by the scenario manager)."""

    def robot_xy(self) -> Sequence[float]: ...

    def speaker_xy(self, speaker_id: str) -> Optional[Sequence[float]]: ...

    def event_time(self, name: str) -> Optional[float]: ...


@dataclass
class _Slot:
    utterance: Utterance
    index: int
    trigger_time: Optional[float] = None  # when the triggering fact happened ('at'/'after'/'after_event')
    delivered: List[Tuple[float, str]] = field(default_factory=list)  # (sim_time, message_id)
    requests: List[Tuple[float, Optional[str], int]] = field(default_factory=list)  # (eligible_at, reply_to, n)
    deferred_since: Optional[float] = None
    deferred_reason: Optional[str] = None

    @property
    def eligible_at(self) -> Optional[float]:
        if self.trigger_time is None:
            return None
        return self.trigger_time + self.utterance.delay_s


class DialogueManager:
    """Schedules utterances on simulation time and delivers them into an `Outbox` (module docstring)."""

    def __init__(self, utterances: Sequence[Utterance], outbox: Outbox, rooms: Optional[RoomMap] = None,
                 conversation_range_m: float = 3.0, door_session_s: float = 30.0,
                 speaker_ids: Optional[Mapping[str, str]] = None, event_log=None, clock=None,
                 same_room: bool = True):
        ids = [u.id for u in utterances]
        if len(ids) != len(set(ids)):
            raise ValueError(f'duplicate utterance ids in {ids}')
        for u in utterances:
            if u.trigger[0] == 'after' and u.trigger[1] not in ids:
                raise KeyError(f'utterance {u.id!r} waits for unknown utterance {u.trigger[1]!r}')
        self.utterances = list(utterances)
        self.outbox = outbox
        self.rooms = rooms or RoomMap()
        self.conversation_range_m = float(conversation_range_m)
        self.door_session_s = float(door_session_s)
        self.speaker_ids = dict(speaker_ids or {})  # character id -> public speaker id in envelopes
        self.same_room = bool(same_room)
        self.event_log = event_log
        self._clock = clock
        self.reset()

    # ------------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        self._slots: Dict[str, _Slot] = {u.id: _Slot(u, i) for i, u in enumerate(self.utterances)}
        self._sessions: Dict[str, DialogueSession] = {}
        self._request_count = 0

    # ------------------------------------------------------------------ queries (privileged)
    def get(self, uid: str) -> Utterance:
        return self._slots[uid].utterance

    def ids(self) -> List[str]:
        return [u.id for u in self.utterances]

    def enabled_ids(self) -> List[str]:
        return [u.id for u in self.utterances if u.enabled]

    def is_delivered(self, uid: str) -> bool:
        slot = self._slots.get(uid)
        return bool(slot and slot.delivered)

    def delivered_at(self, uid: str) -> Optional[float]:
        slot = self._slots.get(uid)
        return slot.delivered[0][0] if slot and slot.delivered else None

    def is_pending(self, uid: str) -> bool:
        """Requested or triggered but not delivered yet (includes deferred)."""
        slot = self._slots[uid]
        if slot.requests:
            return True
        return slot.utterance.once and not slot.delivered and slot.trigger_time is not None

    def state(self, uid: str) -> str:
        """'disabled' | 'waiting' (trigger not met) | 'scheduled' (delay running) | 'deferred'
        (eligible, robot not in range/room) | 'delivered'."""
        slot = self._slots[uid]
        u = slot.utterance
        if not u.enabled:
            return 'disabled'
        if u.once and slot.delivered:
            return 'delivered'
        if slot.deferred_since is not None:
            return 'deferred'
        if slot.requests:
            return 'scheduled'
        if u.trigger[0] in ('on', 'manual') or slot.trigger_time is None:
            return 'delivered' if slot.delivered else 'waiting'
        if not u.once and slot.delivered:
            return 'delivered'
        return 'scheduled'

    def states(self) -> Dict[str, str]:
        return {uid: self.state(uid) for uid in self._slots}

    def status(self) -> Dict[str, Any]:
        out = {}
        for uid, slot in self._slots.items():
            out[uid] = {'state': self.state(uid), 'speaker': slot.utterance.speaker,
                        'trigger': list(slot.utterance.trigger), 'eligible_at': slot.eligible_at,
                        'delivered': [t for t, _ in slot.delivered], 'deferred_reason': slot.deferred_reason,
                        'requests': len(slot.requests)}
        out['_sessions'] = {d: {'opened_at': s.opened_at, 'expires_at': s.expires_at, 'occupant': s.occupant,
                                'asks': s.asks} for d, s in self._sessions.items()}
        return out

    # ------------------------------------------------------------------ door sessions
    def open_session(self, door_id: str, sim_time: float, occupant: Optional[str],
                     knock_action_id: Optional[str] = None) -> DialogueSession:
        session = DialogueSession(door_id, float(sim_time), float(sim_time) + self.door_session_s, occupant,
                                  knock_action_id)
        self._sessions[door_id] = session
        self._log('dialogue_session_opened', door_id=door_id, occupant=occupant, expires_at=session.expires_at,
                  knock_action_id=knock_action_id, sim_time=sim_time)
        return session

    def session(self, door_id: str, sim_time: float) -> Optional[DialogueSession]:
        session = self._sessions.get(door_id)
        if session is None:
            return None
        if not session.active(sim_time):
            del self._sessions[door_id]
            self._log('dialogue_session_expired', door_id=door_id, sim_time=sim_time)
            return None
        return session

    # ------------------------------------------------------------------ requests
    def request(self, uid: str, sim_time: float, reply_to: Optional[str] = None) -> bool:
        """Ask for an interaction-triggered utterance (``{"on": ...}``) to be said.

        Returns False (and logs why) when it is disabled, not interaction-triggered, or a once-only
        line that was already said or requested; True when it was queued (it is delivered by the next
        `update`, `delay_s` later).
        """
        slot = self._slots.get(uid)
        if slot is None:
            raise KeyError(uid)
        u = slot.utterance
        reason = None
        if not u.enabled:
            reason = 'disabled'
        elif u.trigger[0] != 'on':
            reason = 'not_interaction_triggered'
        elif u.once and (slot.delivered or slot.requests):
            reason = 'already_said'
        if reason is not None:
            self._log('utterance_request_ignored', utterance=uid, reason=reason, reply_to=reply_to, sim_time=sim_time)
            return False
        self._request_count += 1
        slot.requests.append((float(sim_time) + u.delay_s, reply_to, self._request_count))
        self._log('utterance_requested', utterance=uid, reply_to=reply_to, sim_time=sim_time)
        return True

    def predeliver(self, uid: str, sim_time: float = 0.0, reply_to: Optional[str] = None) -> Dict[str, Any]:
        """Deliver `uid` now as backstory (a skill's reset-time preset, eval-modes design §7.3): claim its
        ``utterance:<uid>`` one-shot guard, post the envelope and mark the slot delivered, so its own
        trigger never fires again and ``after:`` chains behave as if it had been said. Returns the
        envelope. Raises for a disabled line or a once-only line already delivered or claimed."""
        slot = self._slots.get(uid)
        if slot is None:
            raise KeyError(uid)
        u = slot.utterance
        if not u.enabled:
            raise ValueError(f'utterance {uid!r} is disabled: it cannot be pre-delivered')
        if u.once and (slot.delivered or not self.outbox.claim(f'utterance:{uid}')):
            raise ValueError(f'utterance {uid!r} was already delivered')
        slot.requests = []
        if slot.trigger_time is None and u.trigger[0] in ('at', 'after', 'after_event'):
            slot.trigger_time = float(sim_time) - u.delay_s  # its eligibility is spent
        envelope = self._deliver(slot, sim_time, reply_to, 0)
        self._log('utterance_predelivered', utterance=uid, message_id=envelope['message_id'], sim_time=sim_time)
        return envelope

    # ------------------------------------------------------------------ scheduling
    def update(self, sim_time: float, world: DialogueWorld) -> List[Tuple[str, Dict[str, Any]]]:
        """Deliver everything that is due and deliverable now. Returns [(utterance_id, envelope)]."""
        delivered: List[Tuple[str, Dict[str, Any]]] = []
        for _ in range(len(self._slots) + 1):  # chained 'after' triggers may become due in the same update
            self._refresh_triggers(world)
            ready = []
            for slot in self._slots.values():
                u = slot.utterance
                if not u.enabled:
                    continue
                for eligible_at, reply_to, n in self._due_instances(slot, sim_time):
                    ok, reason = self._deliverable(u, world)
                    if ok:
                        ready.append((eligible_at, slot.index, n, slot, reply_to))
                    else:
                        self._defer(slot, sim_time, reason)
            if not ready:
                break
            ready.sort(key=lambda r: (round(r[0], 9), r[1], r[2]))
            for eligible_at, _, n, slot, reply_to in ready:
                if slot.utterance.once and not self.outbox.claim(f'utterance:{slot.utterance.id}'):
                    slot.requests = [r for r in slot.requests if r[2] != n]  # outbox one-shot guard
                    continue
                delivered.append((slot.utterance.id, self._deliver(slot, sim_time, reply_to, n)))
        return delivered

    def _refresh_triggers(self, world: DialogueWorld) -> None:
        for slot in self._slots.values():
            if slot.trigger_time is not None:
                continue
            kind, value = slot.utterance.trigger
            if kind == 'at':
                slot.trigger_time = float(value)
            elif kind == 'after':
                slot.trigger_time = self.delivered_at(value)
            elif kind == 'after_event':
                slot.trigger_time = world.event_time(value)

    @staticmethod
    def _due_instances(slot: _Slot, sim_time: float):
        u = slot.utterance
        if slot.requests:  # interaction-triggered ('on') instances
            return [r for r in slot.requests if r[0] <= sim_time + 1e-9]
        if u.trigger[0] in ('on', 'manual'):
            return []
        if u.once and slot.delivered:
            return []
        eligible = slot.eligible_at
        if eligible is None or eligible > sim_time + 1e-9:
            return []
        if not u.once and slot.delivered and slot.delivered[-1][0] >= eligible:
            return []  # a repeatable timed line is said once per trigger time
        return [(eligible, None, 0)]

    def _deliverable(self, u: Utterance, world: DialogueWorld) -> Tuple[bool, Optional[str]]:
        if not u.requires_range:
            return True, None
        speaker_xy = world.speaker_xy(u.speaker)
        if speaker_xy is None:
            return False, 'speaker_unknown'
        robot_xy = world.robot_xy()
        limit = self.conversation_range_m if u.range_m is None else u.range_m
        distance = math.hypot(float(robot_xy[0]) - float(speaker_xy[0]), float(robot_xy[1]) - float(speaker_xy[1]))
        if distance > limit:
            return False, 'out_of_range'
        if self.same_room and not self.rooms.same_room(robot_xy, speaker_xy):
            return False, 'different_room'
        if u.room is not None and self.rooms.room_of(robot_xy) != u.room:
            return False, 'not_in_required_room'
        return True, None

    def _defer(self, slot: _Slot, sim_time: float, reason: Optional[str]) -> None:
        if slot.deferred_since is None or slot.deferred_reason != reason:
            if slot.deferred_since is None:
                slot.deferred_since = float(sim_time)
            slot.deferred_reason = reason
            self._log('message_deferred', utterance=slot.utterance.id, reason=reason, sim_time=sim_time)

    def _deliver(self, slot: _Slot, sim_time: float, reply_to: Optional[str], n: int) -> Dict[str, Any]:
        u = slot.utterance
        if slot.requests:
            slot.requests = [r for r in slot.requests if r[2] != n]
        speaker = self.speaker_ids.get(u.speaker, u.speaker)
        envelope = self.outbox.post(speaker, u.kind, u.text, sim_time, reply_to=reply_to, source=u.id)
        slot.delivered.append((float(sim_time), envelope['message_id']))
        if slot.deferred_since is not None:
            self._log('message_undeferred', utterance=u.id, deferred_s=round(sim_time - slot.deferred_since, 6),
                      sim_time=sim_time)
        slot.deferred_since = None
        slot.deferred_reason = None
        return envelope

    def _log(self, event: str, **data) -> None:
        if self.event_log is not None:
            self.event_log.log(event, **data)


def build_utterances(dialogue_cfg: Mapping[str, Any], script: Mapping[str, Tuple[str, str]]) -> List[Utterance]:
    """Base utterances from the episode's ``dialogue`` block (``utterances`` then ``extra_utterances``)."""
    out: List[Utterance] = []
    for block in ('utterances', 'extra_utterances'):
        for uid, cfg in dict(dialogue_cfg.get(block) or {}).items():
            if uid.startswith('_') or not isinstance(cfg, Mapping):
                continue
            out.append(Utterance.from_config(uid, cfg, script))
    return out


def resolve_profile(dialogue_cfg: Mapping[str, Any], name: str, base: Sequence[Utterance]) -> ArrivalProfile:
    """The named profile from the episode config; falls back to `mech_arrival_profiles` when the config
    names ``profile_roles`` ({first, second, door}) but does not spell the profiles out."""
    profiles = {k: v for k, v in dict(dialogue_cfg.get('profiles') or {}).items() if not k.startswith('_')}
    if name in profiles and profiles[name]:
        return ArrivalProfile.from_config(name, profiles[name])
    roles = dialogue_cfg.get('profile_roles')
    if roles:
        generated = mech_arrival_profiles(roles['first'], roles['second'], roles['door'],
                                          float(roles.get('start_at_s', 1.0)), float(roles.get('gap_s', 5.0)))
        if name in generated:
            return generated[name]
    if name == 'default' and not profiles:
        return ArrivalProfile('default', {}, tuple(u.id for u in base))
    raise KeyError(f'unknown arrival profile {name!r} (configured: {sorted(profiles)})')
