"""Browse HERA episodes, run a simulator or agent, and evaluate results."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

if not __package__:
    import runpy
    runpy.run_path(str(Path(__file__).with_name("paths.py")), run_name="__main__")

from hera_eval import paths

from hera_eval.splits import resolve_episode_path, split_episodes
from hera_eval.episode.launch import visibility

MODES = ("magic",)


def resolve_episode(spec: str, mode: str, scenes_dir: Path | None) -> Path:
    return resolve_episode_path(spec, split=mode, scenes_dir=scenes_dir)


def _list(args: argparse.Namespace) -> None:
    if args.split:
        rows = [{"episode": name, "path": str(resolve_episode(name, args.split, args.scenes_dir))}
                for name in split_episodes(args.split)]
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            for row in rows:
                print(row["episode"], row["path"], sep="\t")
    else:
        counts = {mode: len(split_episodes(mode)) for mode in MODES}
        if args.json:
            print(json.dumps(counts))
        else:
            for name, count in counts.items():
                print(f"{name:<10} {count} episodes")


def _score_command(argv: list[str]) -> list[str]:
    scorer = paths.SIMULATOR_ROOT / "scripts/hera_score.py"
    return [sys.executable, "-B", str(scorer), "score", *argv]


def _run_episode(args: argparse.Namespace, extra: list[str]) -> int:
    mode = args.mode or os.getenv("HERA_EVAL_MODE", "magic").strip().lower()
    if mode not in MODES:
        raise ValueError("HERA_EVAL_MODE must be magic")
    episode = resolve_episode(args.episode, mode, args.scenes_dir)
    out = args.out.expanduser().resolve()
    settings = {"HERA_EVAL_MODE": mode, **visibility(args.command)}
    if args.scenes_dir is not None:
        settings["HERA_SCENES_DIR"] = str(args.scenes_dir.expanduser().resolve())

    replay = args.command == "replay"
    script = paths.REPO_ROOT / "hera_eval" / ("reference/replay.py" if replay else "episode/serve.py")
    argv = [str(episode), "--out", str(out)]
    if not replay:
        argv += ["--port", str(args.port), "--delivery", args.delivery]
        if args.max_actions is not None:
            argv += ["--max-actions", str(args.max_actions)]
    argv += extra[1:] if extra[:1] == ["--"] else extra

    # An installed Isaac package alone is insufficient. The simulator requires
    # a session started by run_sim_check.py under a GPU slot lock.
    direct = (replay and not args.launch_sim and os.getenv("HERA_SIM_LAUNCHER") == "1"
              and os.getenv("HERA_SIM_LOCK") == "held")
    launcher = paths.SIMULATOR_ROOT / "scripts/pipeline/sim_run.sh"
    command = ["bash", str(launcher), str(out / "sim.log"), str(script), *argv]
    manifest = out / "runs.json"
    score = _score_command(["--runs", str(manifest), "--label", "replay", "--out", str(out / "score")])
    if args.dry_run:
        if direct:
            print(f"os.environ.update({settings!r})")
            print(f"hera_eval.reference.replay.main({argv!r})")
        else:
            print(shlex.join(["env", *(f"{k}={v}" for k, v in settings.items()), *command]))
        if replay and args.score:
            print(shlex.join(score))
        return 0

    out.mkdir(parents=True, exist_ok=True)
    if direct:
        from hera_eval.reference.replay import main as replay_main
        paths.ensure_simulator_importable()
        from evaluation_benchmarks.runtime_api import scoped_environ
        with scoped_environ(settings):
            status = replay_main(argv)
    else:
        status = subprocess.run(command, env={**os.environ, **settings}).returncode
        if status:
            print(f"Simulator exited with status {status}. See {out / 'sim.log'}", file=sys.stderr)
    if status:
        return status

    # Both the agent server and replay produce the same input for the official scorer.
    case_log = out / "case_log.jsonl"
    if case_log.is_file():
        contents = episode.read_bytes()
        spec = json.loads(contents)
        scene = episode.parent.parent.name
        if episode.is_relative_to(paths.SIMULATOR_ROOT):
            ep_rel = episode.relative_to(paths.SIMULATOR_ROOT).as_posix()
        else:
            # Preserve the scene layout and exact external input when moving a run.
            ep_rel = f"scenes/{scene}/episodes/{episode.name}"
            snapshot = out / ep_rel
            if episode != snapshot:
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                snapshot.write_bytes(contents)
        row = {"case_id": spec["case_id"], "scene_id": scene, "repeat_id": "r1",
               "case_log": case_log.name, "episode_json": ep_rel}
        manifest.write_text(json.dumps([row], indent=2) + "\n")
    elif replay and args.score:
        raise FileNotFoundError(f"Cannot score replay without {case_log}")
    if replay and args.score:
        return subprocess.run(score).returncode
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hera-eval", description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    listing = commands.add_parser("splits", aliases=["list"], help="list split sizes or episode IDs and JSON paths")
    listing.add_argument("--split", choices=("magic", "all", "magic80"), help="show episodes in this split")
    listing.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    replay = commands.add_parser(
        "replay", help="run a scripted reference and score the case log", allow_abbrev=False,
        description="Launch Isaac Sim through sim_run.sh, or replay directly inside a running "
                    "run_sim_check.py session with the GPU lock held. Pass simulator arguments after --.")
    replay.add_argument("--launch-sim", action="store_true", help="always use the simulator launcher")
    replay.add_argument("--score", action=argparse.BooleanOptionalAction, default=True,
                        help="score after replay (default on)")
    serve = commands.add_parser("serve", help="launch the simulator and serve one episode to an agent",
                                allow_abbrev=False)
    serve.add_argument("--port", type=int, required=True, help="episode service port")
    serve.add_argument("--delivery", choices=("queue", "steer"), default="queue", help="message delivery (default queue)")
    serve.add_argument("--max-actions", type=int, metavar="N", help="limit agent tool calls (default 400)")
    for cmd in (listing, replay, serve):
        cmd.add_argument("--scenes-dir", type=Path, metavar="DIR", help="scene pack containing <scene>/episodes/")
    for cmd in (replay, serve):
        cmd.add_argument("episode", help="case@scene or a path to an episode JSON")
        cmd.add_argument("--out", required=True, type=Path, metavar="DIR", help="episode output directory")
        cmd.add_argument("--mode", choices=MODES, help="runtime mode (default HERA_EVAL_MODE or magic)")
        cmd.add_argument("--dry-run", action="store_true", help="print resolved commands without starting the simulator")

    # Leave argument parsing, including --help, to each existing command.
    commands.add_parser("run-agent", aliases=["agent", "run"], add_help=False, help="connect an agent to a server")
    commands.add_parser("score", add_help=False, help="score runs with the official evaluator")
    commands.add_parser("report", add_help=False, help="compare scored run directories")
    commands.add_parser("download-assets", add_help=False, help="install baked scenes, objects and robots")
    commands.add_parser("export-viewer", add_help=False, help="export trajectories for offline viewing")
    lock = commands.add_parser("lock", help="verify benchmark hashes or freeze a new lock")
    lock.add_argument("action", choices=("verify", "freeze"))
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args, extra = parser.parse_known_args(argv)
    if args.command == "download-assets":
        from hera_eval.download import main as download
        return download(extra)
    if args.command == "export-viewer":
        from hera_eval.viewer.export_trajectories import main as export_viewer
        return export_viewer(extra)
    if args.command in ("run-agent", "agent", "run", "report"):
        if args.command == "report":
            from hera_eval.reporting.report import main as delegate
        else:
            from hera_eval.agents.run import main as delegate
        # The delegated parsers derive their usage lines from argv[0].
        original = sys.argv[0]
        try:
            sys.argv[0] = f"{parser.prog} {args.command}"
            return delegate(extra) or 0
        finally:
            sys.argv[0] = original
    if args.command == "score":
        return subprocess.run(_score_command(extra)).returncode
    if args.command in ("splits", "list", "lock") and extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    if args.command == "lock":
        return subprocess.run([sys.executable, "-B", str(paths.REPO_ROOT / "hera_eval/lock.py"), args.action]).returncode
    try:
        if args.command in ("splits", "list"):
            _list(args)
            return 0
        return _run_episode(args, extra)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"{parser.prog} {args.command}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
