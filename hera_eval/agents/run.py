#!/usr/bin/env python3
"""Drive one HERA episode's conversation with an agent harness.

    python3 -m hera_eval.agents.run --harness codex|claude|agy --delivery steer|queue \\
        --model MODEL --effort EFFORT --port PORT --out EPISODE_DIR

The simulator's service must already be listening on PORT (hera_eval/episode/serve.py). The
driver stays outside the agent's filesystem sandbox; `--prefix-file` holds the sandbox command
the harness is started under. No simulator or third-party Python package is imported here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

if not __package__:
    import runpy
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "paths.py"), run_name="__main__")

from hera_eval.agents.driver import Driver
from hera_eval.agents.harnesses import HARNESSES


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--harness', choices=tuple(HARNESSES), required=True)
    ap.add_argument('--delivery', choices=('steer', 'queue'), required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--effort', default='high')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--auth', choices=('subscription', 'apikey'), default='subscription')
    ap.add_argument('--api-key-env', help="variable holding the key (default: the harness's own)")
    ap.add_argument('--base-url', help="another provider's endpoint speaking the harness's protocol")
    ap.add_argument('--executable', help='harness binary (also used by offline process tests)')
    ap.add_argument('--prefix-file', type=Path, help='JSON argv prefix, e.g. the bwrap sandbox')
    ap.add_argument('--bridge', default=str(Path(__file__).resolve().with_name('mcp_bridge.py')))
    ap.add_argument('--bridge-log', help='path as seen inside the harness sandbox')
    ap.add_argument('--timeout', type=float, default=3600, help='maximum silence from harness, seconds')
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    args.prefix = json.loads(args.prefix_file.read_text()) if args.prefix_file else []
    args.bridge_log = args.bridge_log or str(args.out / 'tools.jsonl')
    return Driver(args).run()


if __name__ == '__main__':
    raise SystemExit(main())
