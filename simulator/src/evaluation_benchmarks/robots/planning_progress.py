"""Bounded local planning telemetry, never a physics/qualification input."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

_ACTIVE = None


class Progress:
    def __init__(self, name, stats):
        self.name, self.stats = name, stats
        self.started = time.time()
        self.candidates = 0
        self.pass_name = None
        self.pass_candidate_total = None
        self.last = 0.

    def publish(self, *, finished=False, force=False):
        path = os.environ.get('HERA_PLANNING_PROGRESS_PATH')
        now = time.time()
        if not path or (not force and now - self.last < 5):
            return
        self.last = now
        value = {'schema': 'hera-planning-progress/v1', 'writer_pid': os.getpid(),
                 'phase': self.name, 'phase_state': 'finished' if finished else 'active',
                 'phase_started_at': self.started, 'observed_at': now, 'phase_elapsed_s': now-self.started,
                 'candidates_tested': self.candidates, 'planning_pass': self.pass_name,
                 'pass_candidate_total': self.pass_candidate_total, 'remaining_candidates': None,
                 'remaining_reason': 'Future native-clearance-dependent choices are not yet enumerated.',
                 'ik': dict(self.stats)}
        try:
            p = Path(path)
            temp = p.with_suffix(p.suffix + '.tmp')
            temp.write_text(json.dumps(value, allow_nan=False) + '\n')
            temp.replace(p)
        except (OSError, ValueError, TypeError):
            # Observability must never change a planner verdict or error.
            pass


@contextmanager
def phase(name, stats):
    global _ACTIVE
    previous = _ACTIVE
    progress = _ACTIVE = Progress(name, stats)
    progress.publish(force=True)
    try:
        yield progress
    finally:
        progress.publish(finished=True, force=True)
        _ACTIVE = previous


def candidate(pass_name, total=None):
    if _ACTIVE is not None:
        _ACTIVE.candidates += 1
        _ACTIVE.pass_name, _ACTIVE.pass_candidate_total = pass_name, total
        _ACTIVE.publish()
