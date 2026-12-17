"""The HERA case log: one JSON-lines schema for every blueprint case (CLAUDE.md, "log per run").

Every record is one line ``{"t", "step", "kind", "case", "layout", "run", ...}``:

* ``t`` is episode time (simulation seconds since the episode's last (re)start, the scenario clock);
  ``sim_time`` is the demo's own monotonic step clock when the caller knows it; ``wall_time`` is the
  host clock (ISO 8601), for reading the file next to other logs only (it is the one field that differs
  between replays);
* ``kind`` is one of `KINDS`; the remaining keys are the kind's fields (`KIND_FIELDS` lists the required
  ones, a record may add more).

The kinds cover what CLAUDE.md asks to be scorable: room entries, pick/release events, containment and
delivery state changes, speech in both directions, timers, teleports and despawns, door and drawer
states, objects on the floor, plus the story events, recorded outcomes and the episode's start and end;
hazard stories add pours (a tilted container over a target), visual-effect switches (fire / smoke) and alarms.
Evaluation (scoring) is out of scope for batch 1: the log is the input it will read.

`CaseLog` keeps every record in memory (``records``) and appends it to ``path`` as it happens (flushed,
so a killed run keeps what it logged). ``reset()`` starts a new run section: the file is not truncated,
a ``run_reset`` record separates the runs and ``run_index`` counts them.

Pure Python; importable before SimulationApp.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
from typing import Any, Callable, Dict, List, Mapping, Optional

SCHEMA_VERSION = 1

# kind -> required fields (beyond the envelope)
KIND_FIELDS: Dict[str, tuple] = {
    'episode_start': ('robot', 'objects'),
    'run_reset': (),
    'room_enter': ('who', 'room', 'room_type'),
    'room_exit': ('who', 'room', 'room_type'),
    'pick': ('object',),
    'assisted_object_skill': ('operation', 'skill_status', 'holding_basis'),
    'release': ('object', 'how'),
    'contain_in': ('volume', 'object'),
    'contain_out': ('volume', 'object'),
    'delivery': ('delivery', 'object', 'ok'),
    'speech': ('direction', 'speaker', 'text'),
    'timer_start': ('timer', 'duration_s'),
    'timer_expire': ('timer',),
    'teleport': ('target', 'to'),
    'despawn': ('object',),
    'slip': ('object',),
    'flag': ('object', 'flag', 'value'),
    'appliance_cycle_state': ('appliance_id', 'state', 'door_locked', 'sim_time'),
    'appliance_start_pressed': ('appliance_id', 'started', 'sim_time'),
    'appliance_state': ('appliance', 'state'),
    'floor_on': ('object',),
    'floor_off': ('object',),
    'story_event': ('event',),
    'outcome': ('key', 'value'),
    'pour': ('object', 'target', 'state'),       # a tilted container over a target: state start / stop
    'fx': ('fx', 'state'),                       # a visual effect layer switched (fire / smoke / off)
    'alarm': ('alarm', 'state'),                 # an alarm switched on / off
    'tilt': ('object', 'state'),                 # held_over (carried past its tilt limit) / tipped / upright
    'count': ('group', 'total'),
    'stack': ('stack', 'object', 'count'),       # objects stacked under one (M11: books under the laptop)                 # watched objects resting in a group of volumes: total + per volume
    'track': ('object', 'at'),                   # a watched object's pose over time (moving, then once at rest)
    'spill': ('object', 'carrier'),              # an item left a carrier while the carrier was held or moving
    'interval': ('name', 's'),                   # time between two story events (or the start and one)
    'proximity': ('watch', 'state'),             # the robot base came within / left a radius of an anchor (H04)
    'show': ('object', 'part', 'visible'),        # a part of a placed object shown / hidden (M14: a brewed mug's coffee)
    'view': ('watch', 'state'),                  # an appliance opened / closed and what the robot saw meanwhile (M06)
    'robot_pose': ('xy', 'yaw_deg'),             # the base pose at ``pose_log.hz`` (opt-in; E06: approach endpoints)
    'terminal_object_state': ('schema', 'clock_before', 'clock_after', 'objects', 'measurement_status'),
    'episode_end': ('reason',),
    # Diagnostic continuation only; never replaces the original scored end.
    'post_horizon_task_completion': ('reason', 'original_termination', 'summary'),
}
KINDS = tuple(KIND_FIELDS)
ENVELOPE = ('t', 'step', 'kind', 'case', 'layout', 'run')


def _round(value: Any, digits: int = 4) -> Any:
    """Floats rounded for the log (positions to 0.1 mm), recursively; other values unchanged."""
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, (list, tuple)):
        return [_round(v, digits) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _round(v, digits) for k, v in value.items()}
    try:  # numpy scalars / arrays without importing numpy here
        if hasattr(value, 'tolist'):
            return _round(value.tolist(), digits)
    except Exception:
        pass
    return value


class CaseLog:
    """JSON-lines writer of the case log (module docstring)."""

    def __init__(self, path: Optional[str] = None, case: str = '', layout: str = '', run: str = '',
                 clock: Optional[Callable[[], float]] = None, step: Optional[Callable[[], int]] = None,
                 sim_clock: Optional[Callable[[], float]] = None, strict: bool = True, wall_clock: bool = True):
        self.path = str(path) if path else None
        self.case, self.layout, self.run = str(case), str(layout), str(run)
        self.clock = clock or (lambda: 0.0)
        self.step = step or (lambda: 0)
        self.sim_clock = sim_clock
        self.strict = bool(strict)
        self.wall_clock = bool(wall_clock)
        self.records: List[Dict[str, Any]] = []
        self.run_index = 0
        self._fh = None
        if self.path:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)) or '.', exist_ok=True)
            self._fh = open(self.path, 'a', encoding='utf-8')

    def log(self, kind: str, **fields) -> Dict[str, Any]:
        if kind not in KIND_FIELDS:
            if self.strict:
                raise ValueError(f'unknown case-log kind {kind!r} (allowed: {KINDS})')
        else:
            missing = [f for f in KIND_FIELDS[kind] if f not in fields]
            if missing and self.strict:
                raise ValueError(f'case-log {kind!r} record without {missing}')
        record: Dict[str, Any] = {'t': round(float(self.clock()), 4), 'step': int(self.step()), 'kind': kind,
                                  'case': self.case, 'layout': self.layout, 'run': self.run,
                                  'run_index': self.run_index}
        if self.sim_clock is not None:
            record['sim_time'] = round(float(self.sim_clock()), 4)
        if self.wall_clock:
            record['wall_time'] = _dt.datetime.now().astimezone().isoformat(timespec='milliseconds')
        for key, value in fields.items():
            if key in record:
                raise ValueError(f'case-log field {key!r} collides with the envelope')
            record[key] = _round(value)
        self.records.append(record)
        if self._fh is not None:
            self._fh.write(json.dumps(record, default=str) + '\n')
            self._fh.flush()
        return record

    def reset(self) -> None:
        """A new run section (episode reset): records stay in the file, the memory list restarts."""
        self.run_index += 1
        self.records = []
        self.log('run_reset')

    def of_kind(self, *kinds: str) -> List[Dict[str, Any]]:
        return [r for r in self.records if r['kind'] in kinds]

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def read_case_log(path: str, run_index: Optional[int] = None) -> List[Dict[str, Any]]:
    """The records of a case-log file (all runs, or one ``run_index``)."""
    out = []
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if run_index is None or rec.get('run_index') == run_index:
                out.append(rec)
    return out
