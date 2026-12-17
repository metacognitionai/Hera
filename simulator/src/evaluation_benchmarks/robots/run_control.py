"""Operator control of a running step (hera-gpud only): search progress lines, an opt-in search time budget and a
release interrupt. Never a physics or scoring input: by default it only counts IK calls and prints progress.

`ArmModel.ik` calls `ik_call()` once per IK solve (every search goes through it) and the gpud child wraps `ctx.tick`
with `tick()` while a job runs. So:

- a search (wall time with no physics tick) prints a `[search]` progress line to the child log every
  PROGRESS_S seconds (step, seconds searching, IK calls, the planning phase and candidates, if one is active);
- with a budget (`begin_step(..., budget_s=N)`), a search that runs longer than N s between two physics ticks fails
  the step with SearchBudgetExceeded (off by default);
- `request_interrupt(reason)` (another thread) makes the next IK call or physics tick raise ReleaseInterrupt, before
  the tick advances physics, so the step ends at once and the segment can be finished and archived.

Both are BaseException subclasses (StepAbort), so a search's own `except Exception` retry loops can't swallow them;
CaseRollout.run records them as the step's failure like any other error.
"""
import os
import threading
import time

PROGRESS_S = float(os.environ.get('HERA_SEARCH_PROGRESS_S', '30'))


class StepAbort(BaseException):
    """Ends the current step at once; CaseRollout.run records it as the step's error."""


class SearchBudgetExceeded(StepAbort):
    pass


class ReleaseInterrupt(StepAbort):
    pass


class _State:
    def __init__(self):
        self.lock = threading.Lock()
        self.interrupt = None
        self.step = None            # (index, action label) of the running step, else None
        self.budget_s = None
        self.search_started = time.monotonic()
        self.ik_calls = 0           # IK calls in the current search (since the last tick)
        self.step_ik_calls = 0
        self.last_print = self.search_started
        self.longest_search_s = 0.0
        self.counted_depth = 0      # inside an IK solve already counted by a wrapping solver (`counted_solve`)


_S = _State()


def begin_step(index, label, budget_s=None, now=None):
    """Called before step `index` runs; budget_s None or 0 means no budget."""
    now = time.monotonic() if now is None else now
    if budget_s is not None and float(budget_s) < 0:
        raise ValueError('search budget must be positive')
    _S.step, _S.budget_s = (index, label), (float(budget_s) or None) if budget_s else None
    _S.search_started = _S.last_print = now
    _S.ik_calls = _S.step_ik_calls = 0
    _S.longest_search_s = 0.0


def end_step():
    """The step's search statistics; clears the step."""
    out = dict(ik_calls=_S.step_ik_calls, longest_search_s=round(_S.longest_search_s, 1), budget_s=_S.budget_s)
    _S.step, _S.budget_s = None, None
    return out


def request_interrupt(reason):
    with _S.lock:
        _S.interrupt = str(reason)


def clear_interrupt():
    with _S.lock:
        _S.interrupt = None


def interrupted():
    return _S.interrupt


def _check_interrupt():
    if _S.interrupt is not None:
        raise ReleaseInterrupt(_S.interrupt)


def tick():
    """Before a physics tick: honour an interrupt; the tick ends the current search."""
    _check_interrupt()
    if _S.step is not None:
        now = time.monotonic()
        _S.longest_search_s = max(_S.longest_search_s, now - _S.search_started)
        _S.search_started = _S.last_print = now
        _S.ik_calls = 0


def ik_call(now=None):
    """Once per IK solve."""
    _check_interrupt()
    if _S.counted_depth:
        return              # the solver wrapping this one already counted the solve and checked the budget
    _S.ik_calls += 1
    _S.step_ik_calls += 1
    if _S.step is None:
        return
    now = time.monotonic() if now is None else now
    searching = now - _S.search_started
    if now - _S.last_print >= PROGRESS_S:
        _S.last_print = now
        print(f'[search] {progress_line(searching)}', flush=True)
    if _S.budget_s is not None and searching > _S.budget_s:
        _S.longest_search_s = max(_S.longest_search_s, searching)
        raise SearchBudgetExceeded(f'step {_S.step[0]} {_S.step[1]}: searched {searching:.0f} s without a physics '
                                   f'tick (budget {_S.budget_s:.0f} s; {_S.ik_calls} IK calls)')


class counted_solve:
    """Context for an IK solver that wraps another (`robots.planning_ik`): it calls `ik_call()` once itself, and an
    `ik_call()` from the wrapped solver inside this block isn't counted again (the interrupt is still honoured)."""

    def __enter__(self):
        _S.counted_depth += 1
        return self

    def __exit__(self, *exc):
        _S.counted_depth -= 1
        return False


def progress_line(searching):
    line = f'step {_S.step[0]} {_S.step[1]}: searching {searching:.0f} s, {_S.ik_calls} IK calls'
    if _S.budget_s is not None:
        line += f' (budget {_S.budget_s:.0f} s)'
    try:
        from . import planning_progress
        active = planning_progress._ACTIVE
        if active is not None:
            line += f', phase {active.name}, {active.candidates} candidates'
            if active.pass_name:
                line += f' (pass {active.pass_name}{"/" + str(active.pass_candidate_total) if active.pass_candidate_total else ""})'
    except Exception:
        pass
    return line
