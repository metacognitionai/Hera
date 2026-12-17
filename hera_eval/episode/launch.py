"""Start and close one episode in the simulator (shared by the scripts that run in it).

    with episode(path, out, "replay", extra) as (session, env, spec, report):
        ...

Everything a run writes goes to `out`: `events.jsonl` and `actions.jsonl` as it goes, and on
closing `<kind>.json` (the report) and `case_log.jsonl`, the native case log that the official
scorer reads. An exception inside the block is recorded in the report and the simulator is
closed with a failing status.

`HERA_EVAL_MODE` defaults to `magic`.
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Iterator, Sequence, Tuple

from hera_eval.paths import SIMULATOR_ROOT, ensure_simulator_importable


def _local_textures_enabled() -> bool:
    return os.environ.get("HERA_LOCAL_TEXTURES", "1").lower() not in ("0", "false", "no")


def visibility(kind: str) -> dict[str, str]:
    """Apply visibility defaults independently so either flag can be overridden."""
    replay = kind == "replay"
    return {"HERA_BLIND_ENTITIES": os.getenv("HERA_BLIND_ENTITIES", "0" if replay else "1"),
            "HERA_KNOWN_FIXTURES": os.getenv("HERA_KNOWN_FIXTURES", "1" if replay else "0")}


@contextlib.contextmanager
def episode(episode_json: str | Path, out: Path, kind: str, extra: Sequence[str] = (),
            delivery: str = "queue") -> Iterator[Tuple[Any, Any, Dict[str, Any], Dict[str, Any]]]:
    """A reset episode with a `PlanningSession` on it. Yields (session, env, episode file, report)."""
    eval_mode = os.environ.get("HERA_EVAL_MODE", "magic").strip().lower()
    if eval_mode != "magic":
        raise ValueError(f"HERA_EVAL_MODE must be magic (got {eval_mode!r})")
    ensure_simulator_importable()
    from evaluation_benchmarks import runtime_api
    from hera_eval.interface.session import environment_settings

    # operable_area reads reach only once. Configure it before importing the simulator.
    settings = environment_settings()
    settings["environ"].update(visibility(kind))
    with runtime_api.scoped_environ(settings["environ"]):
        with _running(episode_json, out, kind, extra, delivery, settings) as result:
            yield result


@contextlib.contextmanager
def _running(episode_json, out, kind, extra, delivery, settings):
    from evaluation_benchmarks import runtime_api
    from hera_eval.models.navigation.navigator import make_navigator
    from hera_eval.models.manipulation.manipulator import make_manipulator
    from hera_eval.interface.session import PlanningSession

    session_config = runtime_api.SessionConfig.from_env()
    manipulator = make_manipulator(out)             # HERA_MANIPULATOR: assisted skills only, or a model behind `pick`
    if manipulator is not None:
        settings["config"].update(manipulator.config)

    runtime_api.evidence().require_launcher(Path(sys.argv[0]).name)
    # The facade doesn't export the environment classes. Build with model-specific
    # options (control_hz, delta_reference) before handing the environment to it.
    from evaluation_benchmarks import assets
    from evaluation_benchmarks.scenario import blueprint_case, episode_registry
    from evaluation_benchmarks.vla import HeraEnv, HeraEnvConfig

    episode_json = Path(episode_json).resolve()
    spec = json.loads(episode_json.read_text())
    scene_id = assets.episode_scene_id(episode_json)
    name = f'{spec["episode"]}@{scene_id}'
    run = f'{kind}_{time.strftime("%Y%m%d_%H%M%S")}_{os.getpid()}'
    out.mkdir(parents=True, exist_ok=True)
    # An external pack may override a bundled episode or add one absent from the registry.
    # In both cases the simulator must load the same file as the planning session.
    env = HeraEnv(HeraEnvConfig(episode=name, run_name=run, cameras=session_config.cameras,
                                case_factory=None if name in episode_registry.EPISODES else blueprint_case.build_case,
                                case_kwargs={"episode_json": str(episode_json), "run_name": run},
                                log_file=str(out / "events.jsonl"), demo_args=tuple(extra), **settings["config"]))
    runtime = runtime_api.EpisodeRuntimeFacade(env, session_config)
    report: Dict[str, Any] = {"episode": name, "run": run, "eval_mode": "magic"}
    session = None
    recorder = None
    try:
        runtime.reset()
        try:
            import omni.usd

            lighting = runtime_api.scene_lighting()
            stage = omni.usd.get_context().get_stage()
            report["interior_lights"] = lighting.install_appliance_interior_lights(stage, spec, env=env)
            if scene_id == "kujiale_0101":
                report["room_lights"] = lighting.install_missing_room_lighting(stage, spec, env.ctx.scene_root)
        except Exception as error:
            report["interior_lights_error"] = f"{type(error).__name__}: {error}"
        recording = os.environ.get("HERA_RECORD_VIDEO", "") not in ("", "0")
        if recording or _local_textures_enabled():
            # The renderer can silently miss textures on network filesystems.
            import omni.usd
            from hera_eval.episode.textures import localize

            receipt = localize(omni.usd.get_context().get_stage(), out)
            report["local_textures"] = {k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in receipt.items()}
        navigator = make_navigator(spec, out, name)        # HERA_NAVIGATOR: the planner, or a navigation model
        session = PlanningSession(env, spec, navigator=navigator, out_dir=out, delivery=delivery,
                                  manipulator=manipulator, session_config=session_config)
        if hasattr(navigator, "bind_public_registry"):
            navigator.bind_public_registry(session.registry)
        if recording:
            from hera_eval.episode.recorder import Recorder
            recorder = Recorder.for_env(env, session, out / "video")
        yield session, env, spec, report
        report["time"] = session.status()["time"]
        if not session.done:
            session.end(f"the {kind} ended")
    except Exception as error:                        # report it, then let the launcher see the failure
        report["error"] = f"{type(error).__name__}: {error}"
        report["traceback"] = traceback.format_exc()
        print(report["traceback"], flush=True)
    finally:
        if recorder is not None:
            recorder.close()
            report["video"] = {"frames": recorder.frames, "fps": recorder.fps}
        if session is not None:
            session.shutdown()
        # Write everything before closing: closing the simulator can end the process.
        for path in (SIMULATOR_ROOT / "outputs" / "hera_cases").glob(f"**/{run}_case_log.jsonl"):
            shutil.copy(path, out / "case_log.jsonl")
        (out / f"{kind}.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
        runtime.close(0 if report.get("error") is None else 1)
