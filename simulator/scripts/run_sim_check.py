"""Run an Isaac integration script with generated caches/logs inside this workspace.

From the simulator directory, use the slot launcher with an active Isaac Sim Python
environment, or select one via ``HERA_PYTHON`` or ``HERA_CONDA_ENV``.

    bash scripts/pipeline/sim_run.sh outputs/replay_check/sim.log \\
        ../hera_eval/reference/replay.py scenes/kujiale_0058/episodes/E01_cold_soup.json --out outputs/replay_check

Remaining arguments are passed to the target script.

Besides the cache/log folders it exports, for the target script:
* ``HERA_SIM_LAUNCHER=1``: the script was started by this launcher;
* ``HERA_SIM_LOCK=held|free|absent``: whether the slot's GPU lock was held by the enclosing ``flock`` when
  the launcher started (probed with a non-blocking flock of our own, released at once). Simulator tests that
  write audit evidence refuse to run unless both say so (``evaluation_benchmarks.core.evidence.require_launcher``):
  a bare ``python tests/<file>.py``, or a launch without the lock, cannot overwrite evidence or share a slot.

Scenes and robots load from the asset disk (``HERA_ASSET_ROOT``, default ``assets.DEFAULT_ASSET_ROOT``;
``evaluation_benchmarks.core.assets``); the launcher warns when that folder is missing, since Kit would otherwise
fail later with an unresolved-layer error deep inside the scene load.

The pipeline permits at most two parallel sessions (``HERA_SIM_SLOT``, default 0). Each slot isolates
its Kit profile, shader cache and PhysX cooking cache. Slot 0 uses ``outputs/sim_runtime`` and locks
``outputs/sim_runtime/isaac.lock``. Slot 1 uses ``outputs/sim_runtime/slot1`` and locks
``outputs/sim_runtime/isaac.lock.1``. A fresh slot recompiles shaders on its first render (~1 min).
Locked launches are spaced by at least 180 seconds, under a separate startup lock.
The enclosing slot stays locked while waiting; startup state survives cache cleanup.
"""
import os
from pathlib import Path
import runpy
import sys


def record_exit_status(code):
    """Preserve the script result before Kit's shutdown hooks can replace the process exit code."""
    from evaluation_benchmarks.core.evidence import record_sim_exit_status
    record_sim_exit_status(code)


def main():
    root = Path(__file__).resolve().parents[1]
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    base = root / 'outputs' / 'sim_runtime'
    slot = int(os.environ.get('HERA_SIM_SLOT', '0') or 0)
    if slot < 0:
        raise SystemExit('HERA_SIM_SLOT must be >= 0')
    runtime = base if slot == 0 else base / f'slot{slot}'
    lock = base / ('isaac.lock' if slot == 0 else f'isaac.lock.{slot}')
    runtime.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root / 'src'))
    from evaluation_benchmarks.core import assets
    from evaluation_benchmarks.core.evidence import LAUNCHER_ENV, LOCK_ENV, lock_state

    os.environ[LAUNCHER_ENV] = '1'
    os.environ['HERA_SIM_SLOT'] = str(slot)
    os.environ[LOCK_ENV] = lock_state(lock)
    if not assets.HERA_ASSET_ROOT.is_dir():
        print(f'[run_sim_check] warning: the asset root {assets.HERA_ASSET_ROOT} (HERA_ASSET_ROOT) does not exist; '
              'HERA scenes and robots will not load', flush=True)
    if os.environ[LOCK_ENV] != 'held':
        print(f'[run_sim_check] warning: {lock.relative_to(root)} is {os.environ[LOCK_ENV]} (not held by an enclosing '
              'flock); evidence-writing simulator tests will refuse to run', flush=True)
    for name, subdir in {
        'XDG_CACHE_HOME': 'cache', 'XDG_CONFIG_HOME': 'config', 'XDG_DATA_HOME': 'data',
        'CUDA_CACHE_PATH': 'cuda', 'WARP_CACHE_PATH': 'warp', 'TORCH_HOME': 'torch',
        'TMPDIR': 'tmp', 'MPLCONFIGDIR': 'matplotlib',
    }.items():
        path = runtime / subdir
        path.mkdir(exist_ok=True)
        os.environ[name] = str(path)
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.dont_write_bytecode = True
    script = Path(sys.argv[1]).resolve()
    sys.path.insert(1, str(script.parent))
    sys.argv = [str(script), *sys.argv[2:], '--portable-root', str(runtime / 'kit'),
                '--/app/settings/persistent=false', '--/crashreporter/enabled=false']
    try:
        if os.environ[LOCK_ENV] == 'held':
            from evaluation_benchmarks.core.sim_startup import wait_for_sim_start
            wait_for_sim_start(root)
        runpy.run_path(str(script), run_name='__main__')
    except SystemExit as exc:
        record_exit_status(exc.code if isinstance(exc.code, int) else 0 if exc.code is None else 1)
        raise
    except KeyboardInterrupt:
        record_exit_status(130)
        raise
    except BaseException:
        record_exit_status(1)
        raise
    else:
        record_exit_status(0)


if __name__ == '__main__':
    main()
