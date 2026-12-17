"""Serve one episode's planning actions to an agent process.

Runs in the simulator process, on the simulator thread, after `HeraEnv.reset()`. Clients
connect over TCP and exchange JSON lines:

    -> {"action": "describe"}                     <- tools, instructions, delivery mode
    -> {"action": "start"}                        <- the first Result
    -> {"action": "navigate", "args": {"target": "fridge_1"}}  <- a Result
    -> {"action": "messages"}                     <- what people have said since the last such call
    -> {"action": "idle"}                         <- the robot stands still until someone speaks
    ...

`messages` and `idle` are for whoever drives the agent's conversation, never for the agent:
what people say reaches the agent as messages of its conversation, not in a tool result.
Camera frames in a Result are sent as base64 JPEG. Simulation time advances only inside an
action, so a slow model loses no time. The episode ends when the agent calls `finish`, when
the simulator's time limit is reached, or when `max_actions` have been used; if the client
disconnects first, the episode is finished on its behalf and the run is marked as abandoned.
"""
from __future__ import annotations

import base64
import io
import json
import socket
import selectors
from typing import Any, Dict, Mapping, Optional

from hera_eval.interface.results import ACTIONS
from hera_eval.interface.session import PlanningSession
from hera_eval.interface.tools import describe

IMAGE_CAMERA = "head_rgbd"
IMAGE_WIDTH = 768
ARGUMENTS = {"look": ("pan", "tilt"), "navigate": ("target",), "pick": ("target",),
             "place": ("relation", "target", "next_to"), "open": ("target",), "close": ("target",),
             "turn_on": ("target",), "turn_off": ("target",), "wait": ("seconds",), "finish": ()}
# Direct control (`hera_eval.models.direct`): `drive` in the place of `navigate`, `move_hand` in the place of `pick`.
DIRECT_ARGUMENTS = {"drive": ("forward_m", "left_m", "turn_deg", "toward"),
                    "move_hand": ("dx_m", "dy_m", "dz_m", "gripper", "turn_deg")}
ALL_ARGUMENTS = {**ARGUMENTS, **DIRECT_ARGUMENTS}


def encode_image(array: Any, width: int = IMAGE_WIDTH) -> str:
    from PIL import Image
    image = Image.fromarray(array[..., :3])
    if image.width > width:
        image = image.resize((width, round(image.height * width / image.width)))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def public_result(result: Mapping[str, Any], with_images: bool = True) -> Dict[str, Any]:
    """A Result as sent to the agent: every frame encoded, in order."""
    out = {k: v for k, v in result.items() if k != "frames"}
    out["frames"] = [{"when": f["when"], "time": f["time"],
                      "image_jpeg_base64": encode_image(f["image"]) if with_images else None}
                     for f in result.get("frames") or []]
    return out


def call(session: PlanningSession, action: str, args: Mapping[str, Any]) -> Dict[str, Any]:
    """Run one tool by name. Unknown names and stray arguments never reach the session."""
    if action not in getattr(session, "tools", ACTIONS):
        raise ValueError("unknown action or argument")
    # A tool whose skill a model carries out also takes the sentence for that model (`hera_eval.interface.tools`).
    said = {"instruction": args["instruction"]} if "instruction" in args and action in getattr(session, "instructed", ()) else {}
    if set(args) - set(ALL_ARGUMENTS[action]) - set(said):
        raise ValueError("unknown action or argument")
    return getattr(session, action)(*[args.get(name) for name in ALL_ARGUMENTS[action]], **said)


def serve(session: PlanningSession, *, host: str = "127.0.0.1", port: int = 0, delivery: str = "queue",
          max_actions: int = 400, on_listening=None) -> Dict[str, Any]:
    """Serve until the episode is over or the client leaves. Returns how the run ended."""
    session.instruction_required = True     # an agent writes the sentence for every call a model carries out
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((host, port))
    listener.listen()
    if on_listening is not None:
        on_listening(listener.getsockname()[1])
    selector = selectors.DefaultSelector()
    selector.register(listener, selectors.EVENT_READ)
    clients = {}
    controller = None
    used, ended = 0, None

    def respond(connection, payload):
        connection.sendall(json.dumps(payload).encode() + b"\n")

    def request(connection, data):
        nonlocal controller, used, ended
        try:
            action, args = data.get("action"), data.get("args") or {}
            if not isinstance(args, dict):
                raise ValueError("arguments must be an object")
        except (AttributeError, ValueError):
            return {"error": "malformed request"}
        if action == "connect":
            if args.get("role") == "controller":
                if controller is not None and controller != connection:
                    return {"error": "a controller is already connected"}
                controller = connection
            return {"ok": True}
        if action == "describe":
            return describe(delivery, getattr(session, "tools", ACTIONS), getattr(session, "instructed", ()),
                            blind=getattr(session, "blind", False))
        if action == "start":
            return public_result(session.status())
        if action == "messages":
            # Peek does not mark speech delivered. Only a successful harness submission
            # is acknowledged by the driver, so queue-mode finish still fails.
            options = {k: args[k] for k in ("acknowledge", "count") if k in args}
            try:
                messages = session.take_messages(**options)
            except (ValueError, TypeError):
                return {"error": "invalid message acknowledgement"}
            return {"messages": messages, "done": session.done,
                    "time": session.status()["time"]}
        if action == "idle":
            spoken = session.idle_until_spoken_to()
            if session.done and ended is None:
                ended = "time_limit"
            return {"spoken": spoken, "done": session.done, "time": session.status()["time"]}
        if session.done:
            return public_result(session.status(), with_images=False)
        try:
            last = call(session, action, args)
        except (ValueError, TypeError):
            return {"error": "unknown action or argument"}
        used += 1
        if last["done"]:
            ended = "agent_finish" if action == "finish" else "time_limit"
        elif used >= max_actions:
            session.end("action budget used up")
            last["done"] = True
            ended = "action_budget"
        return public_result(last, with_images=action != "finish")

    try:
        while True:
            # No background simulator work: a control request arriving during a tool
            # waits here until that tool returns. Each socket has its own line buffer.
            for key, _ in selector.select():
                connection = key.fileobj
                if connection is listener:
                    connection, _ = listener.accept()
                    clients[connection] = bytearray()
                    selector.register(connection, selectors.EVENT_READ)
                    continue
                try:
                    chunk = connection.recv(65536)
                except ConnectionResetError:
                    chunk = b""
                if not chunk:
                    selector.unregister(connection)
                    del clients[connection]
                    connection.close()
                    if connection == controller or (controller is None and not clients):
                        ended = ended or "client_disconnected"
                        return {"ended": ended, "actions": used, "sim_time": session.status()["time"]}
                    continue
                clients[connection].extend(chunk)
                while b"\n" in clients[connection]:
                    line, _, rest = clients[connection].partition(b"\n")
                    clients[connection] = bytearray(rest)
                    try:
                        data = json.loads(line)
                    except ValueError:
                        payload = {"error": "malformed request"}
                    else:
                        payload = request(connection, data)
                    try:
                        respond(connection, payload)
                    except OSError:
                        # A failed tool client may reconnect; the controller owns the run.
                        if connection == controller or controller is None:
                            ended = ended or "client_disconnected"
                            return {"ended": ended, "actions": used, "sim_time": session.status()["time"]}
                    if ended is not None and controller is None:
                        return {"ended": ended, "actions": used, "sim_time": session.status()["time"]}
    finally:
        if not session.done:
            session.end("the agent left without finishing")
        for connection in clients:
            connection.close()
        selector.close()
        listener.close()
