"""Space Isaac starts while their enclosing simulator slot remains locked.

The startup lock is separate from the fair slot queue: taking the queue again
after acquiring a slot could deadlock a queued worker waiting for that slot.
State lives outside sim_runtime so clearing shader/cooking caches preserves it.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
from pathlib import Path
import stat
import tempfile
import time

MINIMUM_START_GAP_S = 180.0
# Both supported slots may be waiting: a worker can wait behind one startup
# gate, then wait its own gap. Outer execution timeouts allow for both gaps.
STARTUP_TIMEOUT_ALLOWANCE_S = 2 * MINIMUM_START_GAP_S
MAX_SLEEP_S = 30.0


def _atomic_state(path, state):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=path.name+'.', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(state, stream, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def wait_for_sim_start(root, *, minimum_s=MINIMUM_START_GAP_S, clock=None, sleeper=None,
                       boot_id=None, emit=None):
    """Wait and record a start atomically; caller must retain its simulator slot.

    Clock/sleep/boot injection supports fast tests, without a production bypass
    environment variable. Invalid same-boot state fails closed. A previous boot's
    monotonic timestamp cannot constrain the current boot and is replaced.
    """
    if not math.isfinite(minimum_s) or minimum_s < 0:
        raise ValueError('Simulator startup interval must be finite and nonnegative')
    clock = time.monotonic if clock is None else clock
    sleeper = time.sleep if sleeper is None else sleeper
    emit = (lambda message: print(message, flush=True)) if emit is None else emit
    boot_id = Path('/proc/sys/kernel/random/boot_id').read_text().strip() if boot_id is None else boot_id
    if not isinstance(boot_id, str) or not boot_id:
        raise ValueError('Simulator startup requires a boot identity')
    locks = Path(root)/'outputs/pipeline/locks'
    locks.mkdir(parents=True, exist_ok=True)
    state_path = locks/'sim.startup.json'
    descriptor = os.open(locks/'sim.startup.lock', os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError('Simulator startup lock must be a regular file')
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        previous = None
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if not isinstance(state, dict) or state.get('schema_version') != 1 or not isinstance(state.get('boot_id'), str):
                raise ValueError('Invalid simulator startup state')
            if state['boot_id'] == boot_id:
                previous = state.get('monotonic_s')
                if type(previous) not in (int, float) or not math.isfinite(previous) or previous < 0:
                    raise ValueError('Invalid simulator startup timestamp')
        began = clock()
        if previous is not None and previous > began:
            raise ValueError('Simulator startup timestamp is ahead of the current monotonic clock')
        now = began
        while previous is not None and (remaining := previous + minimum_s - now) > 0:
            emit(f'[sim_startup] Waiting {remaining:.1f}s before the next Isaac start (slot remains locked).')
            sleeper(min(remaining, MAX_SLEEP_S))
            now = clock()
        state = {'schema_version': 1, 'boot_id': boot_id, 'monotonic_s': now, 'pid': os.getpid()}
        _atomic_state(state_path, state)
        return {'waited_s': now-began, 'started_monotonic_s': now}
    finally:
        os.close(descriptor)
