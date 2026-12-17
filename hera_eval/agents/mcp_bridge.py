"""MCP stdio server that gives an agent harness the ten planning tools.

    python mcp_bridge.py --port PORT [--host HOST] [--log FILE]

An agent harness (Codex, Claude Code, or any MCP client) starts this as a tool server. It
connects to the planning service running in the simulator (`hera_eval.episode.service.serve`), asks it
for the tool list, and forwards each tool call. It holds no task knowledge of its own and uses
only the standard library, so it runs wherever the agent runs.
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from typing import Any, Dict, Optional

PROTOCOL_VERSION = "2024-11-05"


class Service:
    def __init__(self, host: str, port: int, checkpoint_port: Optional[int] = None) -> None:
        self.stream = socket.create_connection((host, port)).makefile("rwb")
        self.checkpoint_port = checkpoint_port

    def request(self, action: str, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        tool = action not in ("describe", "connect", "start", "messages", "idle")
        if self.checkpoint_port and tool:
            self.checkpoint({"phase": "before", "tool": action})
        self.stream.write(json.dumps({"action": action, "args": args or {}}).encode() + b"\n")
        self.stream.flush()
        line = self.stream.readline()
        if not line:
            raise ConnectionError("the planning service closed the connection")
        reply = json.loads(line)
        if self.checkpoint_port and tool:
            self.checkpoint({"phase": "after", "tool": action, "time": reply.get("time"),
                             "done": reply.get("done", False)})
        return reply

    def checkpoint(self, data: Dict[str, Any]) -> None:
        # Before: a new turn cannot race the driver's delivery acknowledgement.
        # After: the model cannot continue before steering has been submitted.
        with socket.create_connection(("127.0.0.1", self.checkpoint_port)) as connection:
            stream = connection.makefile("rwb")
            stream.write(json.dumps(data).encode() + b"\n")
            stream.flush()
            if stream.readline() != b"ok\n":
                raise ConnectionError("conversation driver did not release the tool result")


def tool_result(reply: Dict[str, Any]) -> Dict[str, Any]:
    """An MCP tool result from a service reply: the Result as JSON text, then its camera frames in order."""
    if "error" in reply:
        return {"content": [{"type": "text", "text": json.dumps(reply)}], "isError": True}
    frames = reply.pop("frames", None) or []
    reply["frames"] = [{"when": f.get("when"), "time": f.get("time")} for f in frames]
    content = [{"type": "text", "text": json.dumps(reply)}]
    for frame in frames:
        if frame.get("image_jpeg_base64"):
            content.append({"type": "image", "data": frame["image_jpeg_base64"], "mimeType": "image/jpeg"})
    return {"content": content, "isError": False}


def handle(message: Dict[str, Any], service: Service, surface: Dict[str, Any], log) -> Optional[Dict[str, Any]]:
    """The reply to one JSON-RPC message, or None for a notification."""
    method, ident = message.get("method"), message.get("id")
    if ident is None:
        return None
    if method == "initialize":
        version = (message.get("params") or {}).get("protocolVersion") or PROTOCOL_VERSION
        result = {"protocolVersion": version, "capabilities": {"tools": {}},
                  "serverInfo": {"name": "hera-planning", "version": "1"}, "instructions": surface["instructions"]}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": surface["tools"]}
    elif method == "tools/call":
        params = message.get("params") or {}
        name, arguments = params.get("name"), params.get("arguments") or {}
        started = time.time()
        if name not in {t["name"] for t in surface["tools"]}:
            reply = {"error": "unknown action or argument"}
        else:
            reply = service.request(name, arguments)
        if log is not None:
            row = {k: v for k, v in reply.items() if k != "frames"}
            row["frames"] = [f.get("when") for f in reply.get("frames") or []]
            log.write(json.dumps({"wall_time": started, "wall_s": round(time.time() - started, 3), "tool": name,
                                  "arguments": arguments, "result": row}) + "\n")
            log.flush()
        result = tool_result(reply)
    else:
        return {"jsonrpc": "2.0", "id": ident, "error": {"code": -32601, "message": "method not found"}}
    return {"jsonrpc": "2.0", "id": ident, "result": result}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--log", help="append one JSON line per tool call (no images)")
    ap.add_argument("--checkpoint-port", type=int, help="driver barrier before returning each tool result")
    args = ap.parse_args(argv)
    service = Service(args.host, args.port, args.checkpoint_port)
    surface = service.request("describe")
    log = open(args.log, "a") if args.log else None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            continue
        reply = handle(message, service, surface, log)
        if reply is not None:
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
