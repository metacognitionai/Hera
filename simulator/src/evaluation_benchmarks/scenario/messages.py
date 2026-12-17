"""Policy-facing text channel: the persistent message outbox and structured action results (MECH §4).

Two things reach the policy besides its own sensors: messages that characters address to the robot
(delivered by `scenario.dialogue`), and acknowledgements of the structured actions it issued
(`knock`, `say`, `handover`, ...). Both are kept here, deliberately separate from the privileged
`EventLog`: the event log records *why* something happened (utterance ids, rejection reasons,
positions), the outbox records only *what the robot was told*.

`Outbox`
    Envelope ``{message_id, seq, sim_time, speaker_id, kind, text, reply_to}``, exactly the MECH §4
    example. ``seq`` is monotonic per run and assigned at delivery time, so sequence order is
    delivery order. A delivered message stays in ``pending()`` until the policy acknowledges it
    (``ack`` is idempotent); ``new_messages()`` returns each message once, on the first observation
    after its delivery. The outbox does not schedule: *when* a line is said is decided by
    `scenario.dialogue.DialogueManager` (sim-time triggers, delays, range deferral), which posts it
    here. One-shot guards (``claim(key)``) back the ``once`` flag of
    utterances. Persistence: every delivery / acknowledgement / reset is appended to a JSONL file
    (canonical JSON, no wall-clock fields), so two runs with the same inputs produce byte-identical
    files and a reset starts a new, comparable segment.

`ActionResults`
    ``new(type) -> action_id`` (``robot_action_017``), then ``set(action_id, ok, status, error)``;
    ``updates()`` returns the results that changed since the previous call (pending -> completed
    transitions are reported again). Errors are the generic policy-facing codes chosen by the
    caller (e.g. ``knock_failed``); privileged reasons never go here.

Pure Python; importable before SimulationApp.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

ENVELOPE_KEYS = ('message_id', 'seq', 'sim_time', 'speaker_id', 'kind', 'text', 'reply_to')


def canonical_json(record: Dict[str, Any]) -> str:
    """Deterministic one-line JSON (sorted keys, no spaces): byte-identical for identical records."""
    return json.dumps(record, sort_keys=True, separators=(',', ':'), ensure_ascii=False, default=str)


def _t(sim_time: float) -> float:
    # Rounded so that float noise from different dt accumulation cannot change the serialized form.
    return round(float(sim_time), 6)


class Outbox:
    """Persistent, policy-facing message queue (see module docstring).

    `event_log` (optional, `EventLog`-like ``log(event, **data)``) receives a privileged
    ``message_delivered`` record per delivery carrying the ``source`` (utterance id), which the
    envelope itself never contains.
    """

    def __init__(self, episode: str, path: Optional[str] = None, event_log=None):
        self.episode = str(episode)
        self.path = path
        self.event_log = event_log
        self.run = 0
        self._file_started = False
        self._init_state()

    def _init_state(self):
        self._seq = 0
        self._messages: List[Dict[str, Any]] = []  # delivered envelopes, seq order
        self._sources: Dict[str, Optional[str]] = {}  # message_id -> utterance id (privileged)
        self._acked: Dict[str, float] = {}  # message_id -> sim_time of first ack
        self._exposed: set = set()  # message ids already returned by new_messages()
        self._claims: set = set()
        self._lines: List[str] = []  # canonical JSONL lines of the current run

    # ------------------------------------------------------------------ writing
    def post(self, speaker_id: str, kind: str, text: str, sim_time: float, reply_to: Optional[str] = None,
             source: Optional[str] = None) -> Dict[str, Any]:
        """Deliver a message now; returns a copy of the envelope."""
        self._seq += 1
        message_id = f'{self.episode}:{self._seq:03d}'
        envelope = {
            'message_id': message_id,
            'seq': self._seq,
            'sim_time': _t(sim_time),
            'speaker_id': str(speaker_id),
            'kind': str(kind),
            'text': str(text),
            'reply_to': reply_to,
        }
        self._messages.append(envelope)
        self._sources[message_id] = source
        self._write({'op': 'deliver', 'envelope': envelope})
        if self.event_log is not None:
            self.event_log.log('message_delivered', message_id=message_id, source=source, speaker_id=speaker_id,
                               kind=kind, reply_to=reply_to, sim_time=_t(sim_time))
        return dict(envelope)

    def claim(self, key: str) -> bool:
        """One-shot guard: True the first time `key` is claimed in this run, False afterwards."""
        if key in self._claims:
            return False
        self._claims.add(key)
        return True

    def claimed(self, key: str) -> bool:
        return key in self._claims

    # ------------------------------------------------------------------ reading (policy side)
    def pending(self) -> List[Dict[str, Any]]:
        """Delivered and not yet acknowledged, in sequence order (copies)."""
        return [dict(m) for m in self._messages if m['message_id'] not in self._acked]

    def new_messages(self) -> List[Dict[str, Any]]:
        """Messages not returned by a previous call (each message is 'new' exactly once)."""
        fresh = [m for m in self._messages if m['message_id'] not in self._exposed]
        self._exposed.update(m['message_id'] for m in fresh)
        return [dict(m) for m in fresh]

    def ack(self, message_id: str, sim_time: float = 0.0) -> bool:
        """Mark a message consumed. Idempotent: acknowledging twice is fine; returns False only for an
        unknown id."""
        if message_id not in self._sources:
            return False
        if message_id not in self._acked:
            self._acked[message_id] = _t(sim_time)
            self._write({'op': 'ack', 'message_id': message_id, 'sim_time': _t(sim_time)})
        return True

    def ack_all(self, sim_time: float = 0.0) -> List[str]:
        ids = [m['message_id'] for m in self._messages if m['message_id'] not in self._acked]
        for message_id in ids:
            self.ack(message_id, sim_time)
        return ids

    # ------------------------------------------------------------------ privileged queries
    def delivered(self) -> List[Dict[str, Any]]:
        return [dict(m) for m in self._messages]

    def source_of(self, message_id: str) -> Optional[str]:
        return self._sources.get(message_id)

    def is_acked(self, message_id: str) -> bool:
        return message_id in self._acked

    def lines(self) -> List[str]:
        """Canonical JSONL lines of the current run (what was appended to the file since the last reset)."""
        return list(self._lines)

    def dump(self) -> str:
        return '\n'.join(self._lines) + ('\n' if self._lines else '')

    # ------------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        """Forget everything of the current run (messages, counters, guards) and start a new
        file segment. The file keeps the history; `read_segments` splits it by run."""
        self.run += 1
        self._init_state()
        if self._file_started:  # a marker only separates runs; a fresh file starts with the first run
            self._append_file({'op': 'reset', 'run': self.run})

    def _write(self, record: Dict[str, Any]) -> None:
        line = canonical_json(record)
        self._lines.append(line)
        self._append_file(record)

    def _append_file(self, record: Dict[str, Any]) -> None:
        if not self.path:
            return
        if not self._file_started:
            # A new Outbox starts a fresh file: the file mirrors this object's runs, not older processes.
            directory = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(directory, exist_ok=True)
            with open(self.path, 'w', encoding='utf-8'):
                pass
            self._file_started = True
        with open(self.path, 'a', encoding='utf-8') as f:
            f.write(canonical_json(record) + '\n')


def read_segments(path: str) -> List[List[str]]:
    """Split an outbox JSONL file into per-run segments (lists of raw lines, reset markers removed)."""
    segments: List[List[str]] = [[]]
    with open(path, encoding='utf-8') as f:
        for raw in f:
            line = raw.rstrip('\n')
            if not line:
                continue
            if json.loads(line).get('op') == 'reset':
                segments.append([])
                continue
            segments[-1].append(line)
    return segments


# ----------------------------------------------------------------------
# action results
# ----------------------------------------------------------------------

@dataclass
class ActionResult:
    """Policy-facing acknowledgement of one structured action.

    `status` is 'pending' (accepted, still consuming simulation time, e.g. a knock), 'completed' or
    'failed'. `error` is a generic code on failure. `data` holds extra public fields (e.g. the id of
    the object that was handed over); never privileged reasons.
    """

    action_id: str
    type: str
    ok: bool
    status: str
    sim_time: float
    error: Optional[str] = None
    data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out = {'action_id': self.action_id, 'type': self.type, 'ok': bool(self.ok), 'status': self.status,
               'sim_time': _t(self.sim_time)}
        if self.error is not None:
            out['error'] = self.error
        out.update(copy.deepcopy(self.data))
        return out


class ActionResults:
    """Registry of action acknowledgements with 'changed since last observation' tracking."""

    def __init__(self, prefix: str = 'robot_action'):
        self.prefix = prefix
        self.reset()

    def reset(self) -> None:
        self._count = 0
        self._results: Dict[str, ActionResult] = {}
        self._dirty: List[str] = []

    def new(self, action_type: str, sim_time: float) -> str:
        self._count += 1
        action_id = f'{self.prefix}_{self._count:03d}'
        self._results[action_id] = ActionResult(action_id, str(action_type), True, 'pending', sim_time)
        return action_id

    def set(self, action_id: str, ok: bool, status: str, sim_time: float, error: Optional[str] = None,
            **data) -> Dict[str, Any]:
        result = self._results[action_id]
        result.ok = bool(ok)
        result.status = status
        result.sim_time = float(sim_time)
        result.error = error
        result.data.update(data)
        if action_id not in self._dirty:
            self._dirty.append(action_id)
        return result.to_dict()

    def get(self, action_id: str) -> Optional[Dict[str, Any]]:
        result = self._results.get(action_id)
        return None if result is None else result.to_dict()

    def updates(self) -> List[Dict[str, Any]]:
        """Results that changed since the previous call, in the order they changed."""
        out = [self._results[a].to_dict() for a in self._dirty]
        self._dirty = []
        return out

    def all(self) -> List[Dict[str, Any]]:
        return [r.to_dict() for r in self._results.values()]

    def count(self) -> int:
        return self._count
