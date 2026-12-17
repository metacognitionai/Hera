"""Serve one episode to an agent through the planning tools, in the simulator.

Agent sessions default to blind registration and unknown fixtures.

    hera-eval serve EPISODE_JSON --out DIR \\
        --port PORT [--delivery queue|steer] [--max-actions N]

Starts the episode, prints `[serve] listening on PORT`, and waits for one agent (through
`hera_eval/agents/mcp_bridge.py`) and the driver of its conversation. Written to DIR: what every run
writes (`hera_eval.episode.launch`), with how the run ended in `serve.json`.
"""
import argparse
from pathlib import Path

if not __package__:
    import runpy
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "paths.py"), run_name="__main__")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episode_json")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--delivery", choices=("queue", "steer"), default="queue")
    ap.add_argument("--max-actions", type=int, default=400)
    args, extra = ap.parse_known_args(argv)

    from hera_eval.episode.launch import episode
    from hera_eval.episode.service import serve

    with episode(args.episode_json, args.out, "serve", extra, delivery=args.delivery) as (session, _env, _spec, report):
        report.update(delivery=args.delivery, max_actions=args.max_actions)
        report.update(serve(session, port=args.port, delivery=args.delivery, max_actions=args.max_actions,
                            on_listening=lambda port: print(f"[serve] listening on {port}", flush=True)))
        print(f'[serve] {report["episode"]}: ended {report.get("ended")} after {report.get("actions")} actions', flush=True)
    return 0 if report.get("error") is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
