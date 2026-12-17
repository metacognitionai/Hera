"""Evidence reports of simulator runs: written incrementally to a run-specific partial file, promoted to the
canonical name atomically only when the run completes, plus a guard that simulator tests run only through
the workspace launcher under the GPU lock.

Why: the kujiale reference rollout and the MECH §8 acceptance parts used to rewrite their canonical report
(`outputs/audit/kujiale0228_episode_test.json`, ...) after every check, starting from `ok: false`. During the
review a concurrent, unlocked `python tests/test_kujiale0228_episode.py` was killed after 8 checks and left
that partial report in place of the 22/22 pass; the acceptance aggregate re-read it and turned MECH §8.4 and
§8.7 red (review findings EVIDENCE-OVERWRITE / R0 / TD-8). Now:

* `RunReport` writes `<stem>.partial.<run_id>.json` while the run goes (atomic temp + rename, so a reader
  never sees half a file) and `finish()` promotes it to `<stem>.json` with `complete: true` and a copy to
  `<stem>.last_complete.json` (and `<stem>.last_pass.json` when it passed). A killed or crashed run leaves
  its partial file for inspection and the canonical evidence untouched. Staged directories (frames) and
  side files (event logs) are promoted with the report.
* `read_report(path)` returns the canonical report when it is complete, else the `last_complete` copy
  (flagged `stale_fallback`), else the incomplete file flagged `complete: false`; `is_complete(report)`
  also recognises reports written before this module (they carry `totals` only when they ran to the end).
* `require_launcher()`: simulator tests call it first in `main()`. `scripts/run_sim_check.py` exports
  `HERA_SIM_LAUNCHER=1` and `HERA_SIM_LOCK=held|free|absent` (whether `outputs/sim_runtime/isaac.lock` was
  held by the enclosing `flock` when it started); a test refuses to run unless launched that way with the
  lock held, so a bare `python tests/<file>.py` cannot overwrite audit evidence or share the GPU.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .assets import REPO_ROOT as ROOT

LAUNCHER_ENV = 'HERA_SIM_LAUNCHER'
LOCK_ENV = 'HERA_SIM_LOCK'
DEFAULT_LOCK = ROOT / 'outputs' / 'sim_runtime' / 'isaac.lock'
LAUNCH_HINT = ('cd "{root}" && bash scripts/pipeline/sim_run.sh outputs/sim.log "{script}" [args]\n'
               'Use an active Isaac Sim Python environment or set HERA_PYTHON or HERA_CONDA_ENV.')


# ---------------------------------------------------------------- launcher / lock guard
def record_sim_exit_status(code: int) -> None:
    """Persist completion before Kit fast shutdown can terminate the process."""
    path = os.environ.get('HERA_SIM_EXIT_STATUS_PATH')
    if path:
        dest = Path(path)
        temporary = dest.with_suffix(dest.suffix + '.tmp')
        temporary.write_text(f'{int(code)}\n')
        temporary.replace(dest)


def lock_state(path=DEFAULT_LOCK) -> str:
    """'held' when another process holds an exclusive flock on `path` (the enclosing `flock` of the documented
    command line), 'free' when nobody does, 'absent' when the file does not exist. Non-blocking probe: a
    successful probe lock is released at once."""
    import fcntl

    path = Path(path)
    if not path.exists():
        return 'absent'
    fd = os.open(str(path), os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return 'held'
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return 'free'
    finally:
        os.close(fd)


def launcher_problem(environ=None) -> Optional[str]:
    """Why this process may not write simulator evidence (None when it may)."""
    env = os.environ if environ is None else environ
    if env.get(LAUNCHER_ENV) != '1':
        return f'not started by scripts/run_sim_check.py ({LAUNCHER_ENV} is not set)'
    if env.get(LOCK_ENV) != 'held':
        return f'the GPU lock outputs/sim_runtime/isaac.lock was not held by an enclosing flock ({LOCK_ENV}={env.get(LOCK_ENV)!r})'
    return None


def require_launcher(script: str, environ=None) -> None:
    """Exit with the documented command line unless started through the launcher under the lock."""
    problem = launcher_problem(environ)
    if problem:
        raise SystemExit(f'{script}: refusing to run: {problem}. This simulator test writes audit evidence; run it as\n  '
                         + LAUNCH_HINT.format(root=ROOT, script=script))


# ---------------------------------------------------------------- reports
def _jsonable(o):
    try:
        import numpy as np

        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def write_json_atomic(path: Path, data: Any, default: Callable = _jsonable) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, indent=1, default=default) + '\n')
    os.replace(tmp, path)


def is_complete(report: Optional[dict]) -> bool:
    """A report of a run that reached its end: `complete: true`, or (written before this module) `totals`
    present and neither `until` nor `dev_start` set."""
    if not isinstance(report, dict):
        return False
    if 'complete' in report:
        return bool(report['complete'])
    return bool(report.get('totals')) and not report.get('until') and not report.get('dev_start')


def companion(path: Path, tag: str) -> Path:
    path = Path(path)
    return path.with_name(f'{path.stem}.{tag}{path.suffix}')


def read_report(path: Path) -> Optional[dict]:
    """The evidence for `path`: the canonical report when complete; else its `last_complete` copy marked
    `stale_fallback` (with why); else the incomplete report marked `complete: false`; None when nothing exists."""
    path = Path(path)
    current = None
    if path.exists():
        try:
            current = json.loads(path.read_text())
        except ValueError:
            current = None
    if is_complete(current):
        current.setdefault('complete', True)
        return current
    fallback = companion(path, 'last_complete')
    if fallback.exists():
        try:
            rep = json.loads(fallback.read_text())
        except ValueError:
            rep = None
        if is_complete(rep):
            rep['stale_fallback'] = {'reason': f'{path.name} is ' + ('missing or unreadable' if current is None else 'incomplete'),
                                     'from': str(fallback)}
            return rep
    if current is not None:
        current['complete'] = False
        return current
    return None


def newer_partials(path: Path) -> List[str]:
    """Partial reports of `path` newer than its canonical file (runs that were killed or crashed since)."""
    path = Path(path)
    since = path.stat().st_mtime_ns if path.exists() else 0
    return sorted(str(p) for p in path.parent.glob(f'{path.stem}.partial.*{path.suffix}') if p.stat().st_mtime_ns >= since)


class RunReport:
    """An evidence report written as the run goes and promoted when it completes (module docstring).

    `data` holds the report; `check(name, ok, **data)` / `measure(key, value)` record and write the partial
    file; `stage_dir(final)` returns a run-specific directory whose files move into `final` on promotion;
    `side_file(final)` a run-specific path for a file promoted with the report (e.g. the event log);
    `finish(ok)` marks the run complete and promotes. Development runs (`--until`, a dev spawn) get their own
    canonical names from the caller, so they never replace a reference run's evidence."""

    def __init__(self, canonical: Path, run_id: Optional[str] = None, printer: Optional[Callable[[str], None]] = print,
                 prefix: str = '[report]'):
        self.canonical = Path(canonical)
        self.run_id = run_id or f'{time.strftime("%Y%m%d-%H%M%S")}-{os.getpid()}'
        self.path = self.canonical.with_name(f'{self.canonical.stem}.partial.{self.run_id}{self.canonical.suffix}')
        self.printer = printer
        self.prefix = prefix
        self.data: Dict[str, Any] = {'ok': False, 'complete': False, 'started': time.strftime('%Y-%m-%d %H:%M:%S'),
                                     'run_id': self.run_id, 'checks': {}, 'beats': [], 'measurements': {}, 'frames': {}}
        self._stages: List[tuple] = []
        self._sides: List[tuple] = []
        self.promoted: Optional[Path] = None

    # -- recording -------------------------------------------------------------------------
    def check(self, name, ok, **data):
        self.data['checks'][name] = {'ok': bool(ok), **data}
        self.write()
        if self.printer:
            self.printer(f'{self.prefix} {"OK  " if ok else "FAIL"} {name}: {json.dumps(data, default=_jsonable)[:700]}')
        return bool(ok)

    def measure(self, key, value):
        self.data['measurements'][key] = value
        self.write()

    def write(self):
        write_json_atomic(self.path, self.data)

    # -- staged outputs -------------------------------------------------------------------------
    def stage_dir(self, final: Path) -> Path:
        final = Path(final)
        stage = final.with_name(f'{final.name}.partial.{self.run_id}')
        stage.mkdir(parents=True, exist_ok=True)
        self._stages.append((stage, final))
        return stage

    def side_file(self, final: Path, retarget: Optional[Callable[[Path], None]] = None) -> Path:
        """A run-specific path for a file promoted with the report. `retarget(final)` is called after the move,
        for a writer that reopens its file by name (an event log appended to after the run, e.g. at shutdown)."""
        final = Path(final)
        side = final.with_name(f'{final.stem}.partial.{self.run_id}{final.suffix}')
        self._sides.append((side, final, retarget))
        return side

    # -- completion -------------------------------------------------------------------------------
    def finish(self, ok: bool, promote: bool = True) -> Path:
        """Mark the run complete (it reached its end, passed or failed) and promote it: staged files move into
        their final directories, side files and the report replace their canonical names atomically, and a
        `last_complete` (and on success `last_pass`) copy of the report is kept. Returns the report's path."""
        self.data['ok'] = bool(ok)
        self.data['complete'] = True
        self.data['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
        self.write()
        if not promote:
            return self.path
        for stage, final in self._stages:
            final.mkdir(parents=True, exist_ok=True)
            for item in sorted(stage.iterdir()) if stage.exists() else ():
                os.replace(item, final / item.name)
            shutil.rmtree(stage, ignore_errors=True)
        for side, final, retarget in self._sides:
            if side.exists():
                os.replace(side, final)
            if retarget is not None:
                retarget(final)
        os.replace(self.path, self.canonical)
        shutil.copyfile(self.canonical, companion(self.canonical, 'last_complete'))
        if ok:
            shutil.copyfile(self.canonical, companion(self.canonical, 'last_pass'))
        self.promoted = self.canonical
        return self.canonical
