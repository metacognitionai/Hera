"""Serve OmniNav (Flow Matching checkpoint) on one GPU with the released inference code.

Model: "OmniNav: A Unified Framework for Prospective Exploration and Visual-Language Navigation"
(ICLR 2026, arXiv 2509.25687), https://github.com/amap-cvlab/OmniNav at e8b4859; weights
https://www.modelscope.ai/models/chongchongjj/OmniNav_Flow (one checkpoint for R2R, RxR and OVON).
Environment: servers/omninav/setup.sh. Pass --source to the checkout.

Everything between the images and the waypoints is the source's own `infer_ovon/agent/waypoint_agent_ovon.py`
with `flow_match` on: `add_frame` (three current views, left, front, right, at 640 x 569; up to 20 earlier
front views at a quarter of that, the first always kept, the closest pair thinned), `generate_infer_prompt`
and `qwen_infer` (five waypoints times 0.3 m, five arrival scores, five heading angles). As there, the
leg is over when all five arrival scores exceed 0.5. The source gives the agent the robot's pose, but the
prompt it builds never contains it; this server passes a constant pose and takes none from the client.

A leg is one episode of the source: `step` 0 starts its history. Request (POST /predict):
  {"instruction": str, "leg": str, "step": int, "views": [left, front, right]}   PNG, base64, 720 x 640 RGB
Reply: {"stop": bool, "waypoints": [[right_m, forward_m] x 5], "angles": [rad x 5, counter-clockwise],
        "arrive": [score x 5], "metrics": {...}}
"""
from __future__ import annotations

import argparse
import base64
import collections
import io
import json
import math
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

VIEW_SIZE = (720, 640)          # the source's sensors (ovon_pano.yaml): width, height
POSE = {"position": [0.0, 0.0, 0.0], "rotation": [1.0, 0.0, 0.0, 0.0]}
LEGS = 64                       # histories kept at once: one per simulator that is mid-leg; more simulators than this lost their legs (HTTP 400)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cache_home = os.environ.get("XDG_CACHE_HOME") or "~/.cache"
    cache = os.path.expanduser(os.environ.get("HERA_CACHE") or os.path.join(cache_home, "hera-servers"))
    parser.add_argument("--model", default=os.path.join(cache, "omninav", "OmniNav_Flow"))
    parser.add_argument("--source", default=os.path.join(cache, "omninav", "source"))
    parser.add_argument("--attention", choices=("flash_attention_2", "sdpa"), default="flash_attention_2")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18082)
    args = parser.parse_args(argv)
    sys.path.insert(0, os.path.join(args.source, "infer_ovon"))

    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from agent import waypoint_agent_ovon as upstream

    torch.set_num_threads(4)
    upstream.flow_match = True
    if args.attention != "flash_attention_2":
        load = upstream.Qwen2_5_VLForConditionalGeneration.from_pretrained
        upstream.Qwen2_5_VLForConditionalGeneration.from_pretrained = classmethod(
            lambda cls, path, **kw: load(path, **{**kw, "attn_implementation": args.attention}))
    started = time.monotonic()
    first = upstream.Waypoint_Agent(args.model, None, require_map=False)
    qwen = first.model
    qwen.model.eval()
    legs = collections.OrderedDict()

    def agent_for(leg, step):
        if step == 0 or leg not in legs:
            if step != 0:
                raise ValueError("unknown leg: a leg starts at step 0")
            agent = object.__new__(upstream.Waypoint_Agent)
            agent.model, agent.promt_template = qwen, first.promt_template
            agent.result_path, agent.require_map = None, False
            agent.topdown_map_list, agent.count_id = [], 0
            agent.reset()
            legs[leg] = agent
            while len(legs) > LEGS:
                legs.popitem(last=False)
        legs.move_to_end(leg)
        return legs[leg]

    def predict(data):
        if set(data) != {"instruction", "leg", "step", "views"}:
            raise ValueError("only instruction, leg, step and views are accepted")
        instruction, leg, step, views = data["instruction"], data["leg"], data["step"], data["views"]
        if not isinstance(instruction, str) or not 1 <= len(instruction) <= 512:
            raise ValueError("invalid instruction")
        if not isinstance(leg, str) or not isinstance(step, int) or isinstance(step, bool) or step < 0:
            raise ValueError("invalid leg or step")
        if not isinstance(views, list) or len(views) != 3:
            raise ValueError("a step needs left, front, right RGB views")
        images = []
        for encoded in views:
            image = Image.open(io.BytesIO(base64.b64decode(encoded, validate=True)))
            if image.size != VIEW_SIZE or image.mode != "RGB":
                raise ValueError("images must be 720x640 RGB")
            images.append(np.asarray(image).copy())
        agent = agent_for(leg, step)
        if agent.total_frame_count != step:
            raise ValueError(f"leg is at step {agent.total_frame_count}, not {step}")
        left, front, right = images
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        with torch.no_grad():
            # The source's act(): add_frame takes left, right, front and orders them left, front, right.
            agent.add_frame([left, right, front], POSE)
            messages = agent.generate_infer_prompt(instruction)
            waypoints, arrive, sin_angle, cos_angle = qwen.qwen_infer(messages)
            arrive = arrive.detach().float().cpu().reshape(-1).tolist()
            waypoints = waypoints.detach().float().cpu().reshape(-1, 2).tolist()
            angles = torch.atan2(sin_angle, cos_angle).detach().float().cpu().reshape(-1).tolist()
        if len(waypoints) != 5 or len(arrive) != 5 or len(angles) != 5 or \
                not all(math.isfinite(v) for v in [*arrive, *angles, *(v for p in waypoints for v in p)]):
            raise RuntimeError("model produced an unexpected or nonfinite output")
        metrics = {"seconds": time.monotonic() - started, "history_frames": len(agent.rgb_list) - 3,
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        print(json.dumps({"instruction": instruction, "step": step, "metrics": metrics}), flush=True)
        return {"stop": sum(score > 0.5 for score in arrive) == 5, "waypoints": waypoints, "angles": angles,
                "arrive": arrive, "metrics": metrics}

    # Fill the allocator with a full history before the renderer can take the memory.
    buffer = io.BytesIO()
    Image.new("RGB", VIEW_SIZE, (127, 127, 127)).save(buffer, format="PNG")
    grey = base64.b64encode(buffer.getvalue()).decode("ascii")
    for step in range(22):
        warmup = predict({"instruction": "Go to the room.", "leg": "warmup", "step": step, "views": [grey] * 3})
    legs.clear()
    info = {"model": args.model, "source": args.source, "attention": args.attention, "torch": torch.__version__,
            "transformers": transformers.__version__, "load_s": time.monotonic() - started,
            "dtype": str(next(qwen.model.parameters()).dtype),
            "parameter_bytes": sum(p.numel() * p.element_size() for p in qwen.model.parameters()),
            "allocated_bytes": torch.cuda.memory_allocated(), "reserved_bytes": torch.cuda.memory_reserved(),
            "device": torch.cuda.get_device_name(), "warmup_metrics": warmup["metrics"],
            "waypoint_units": "metres right, metres forward; radians counter-clockwise"}
    print(json.dumps({"ready": info}), flush=True)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, value):
            body = json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(200, info) if self.path == "/health" else self.reply(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/predict":
                return self.reply(404, {"error": "not found"})
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 64 * 1024 * 1024:
                return self.reply(413, {"error": "invalid request size"})
            try:
                value = predict(json.loads(self.rfile.read(size)))
            except (ValueError, TypeError, KeyError) as exc:
                return self.reply(400, {"error": str(exc)})
            except Exception:
                import traceback
                traceback.print_exc()
                torch.cuda.empty_cache()
                return self.reply(500, {"error": "model inference failed; see server log"})
            self.reply(200, value)

    HTTPServer.request_queue_size = 128      # simulators waiting for their turn are not turned away
    HTTPServer((args.host, args.port), Handler).serve_forever()     # one request at a time


if __name__ == "__main__":
    main()
