"""Serve NavGPT3-8B on one GPU, using its upstream processor and waypoint head.

Run in a separate environment with torch 2.6.0, torchvision 0.21.0 (CUDA 12.4),
transformers 5.18.0, accelerate, bitsandbytes, opencv-python, numpy and pillow.
Pass --source to a pinned checkout of https://github.com/metacognitionai/NavGPT-3.
The default NF4 language weights leave headroom for rendering on a 23 GB L4.
--precision bf16 loads the original weights, whose 8.77B parameters alone need 17.54 GB.
The unused language-generation head stays on CPU; waypoint prediction never calls it.
An inference workspace is reserved before the renderer starts, and kept in the CUDA allocator.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    models = os.path.expanduser(os.environ.get("HERA_MODELS") or "./models")
    parser.add_argument("--model", default=os.path.join(models, "NavGPT3-8B"))
    parser.add_argument("--source", required=True)
    parser.add_argument("--precision", choices=("bf16", "nf4"), default="nf4")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18080)
    args = parser.parse_args(argv)
    sys.path.insert(0, args.source)

    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from navgpt.vla.agent import NavGPTVLA
    from navgpt.vla.checkpoint import validate_checkpoint
    from navgpt.vla.runtime.inference import MODEL_INPUTS, build_prompt
    from navgpt.vla.runtime.models.modeling_navgpt3 import NavGPT3ForConditionalGeneration
    from navgpt.vla.runtime.models.processing_navgpt3 import NavGPT3Processor

    torch.set_num_threads(4)
    validate_checkpoint(args.model)
    options = {}
    if args.precision == "nf4":
        from transformers import BitsAndBytesConfig
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["lm_head", "action_head", "visual"])
    started = time.monotonic()
    model, loading = NavGPT3ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16,
        device_map={"model": "cuda:0", "action_head": "cuda:0", "lm_head": "cpu"} if args.precision == "bf16" else "cuda:0",
        attn_implementation="sdpa",
        output_loading_info=True, **options)
    errors = {key: value for key, value in loading.items() if value}
    if errors:
        raise ValueError(f"checkpoint loading failed: {errors}")
    model.eval()
    # predict_actions uses model + action_head, never lm_head. Keep all waypoint arithmetic
    # in the original precision while saving 1.24 GB of GPU memory for the simulator.
    if args.precision == "nf4":
        model.lm_head.to("cpu")
    torch.cuda.empty_cache()
    processor = NavGPT3Processor.from_pretrained(args.model)
    # The renderer can otherwise consume memory released between policy calls. Keep a pool
    # above the measured full-history activation peak, including room for changing tensor shapes.
    workspace_bytes = 1536 * 1024 * 1024
    workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device="cuda:0")
    del workspace
    info = {"model": args.model, "precision": args.precision, "torch": torch.__version__,
            "transformers": transformers.__version__, "load_s": time.monotonic() - started,
            "parameter_bytes": model.get_memory_footprint(),
            "unused_lm_head_cpu_bytes": sum(p.numel() * p.element_size() for p in model.lm_head.parameters()),
            "workspace_reservation_bytes": workspace_bytes,
            "allocated_bytes": torch.cuda.memory_allocated(), "reserved_bytes": torch.cuda.memory_reserved(),
            "device": torch.cuda.get_device_name(), "history_steps": 16, "visual_tokens": 3072,
            "waypoint_units": "metres, metres, radians; cumulative; forward, left, counter-clockwise"}

    def predict(data):
        if set(data) != {"instruction", "history"}:
            raise ValueError("only instruction and history are accepted")
        instruction, history = data["instruction"], data["history"]
        if not isinstance(instruction, str) or not 1 <= len(instruction) <= 512:
            raise ValueError("invalid instruction")
        if not isinstance(history, list) or not 1 <= len(history) <= 16:
            raise ValueError("history must have one to sixteen steps")
        images, description = [], ""
        names = ("Front View", "Right View", "Back View", "Left View")
        for step, views in enumerate(history):
            if not isinstance(views, list) or len(views) != 4:
                raise ValueError("each step needs front, right, back, left RGB views")
            description += f"Time step {step} "
            for name, encoded in zip(names, views):
                image = Image.open(io.BytesIO(base64.b64decode(encoded, validate=True)))
                if image.size != (400, 400) or image.mode != "RGB":
                    raise ValueError("images must be 400x400 RGB")
                images.append(np.asarray(image).copy())
                description += f"{name} <image>\n "
        # Preserve the released training prompt, codec allocation and embodiment scaling.
        # No global pose, target position, task text or scorer state is accepted by this protocol.
        prompt = NavGPTVLA.PROMPT_TEMPLATE.format(description, instruction)
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        batch = processor(text=build_prompt(prompt), images=images, view_num=4, steps=len(history),
                          max_nav_vis_tokens=3072, temporal_decay=2.0, camera_weights=[2.0, 1.0, 0.5, 1.0],
                          min_tokens_per_image=4, max_tokens_per_image=196, codec_enabled=True,
                          return_tensors="pt")
        inputs = {key: batch[key].to(model.device) for key in MODEL_INPUTS}
        with torch.inference_mode():
            raw = model.predict_actions(**inputs)[0].float().cpu().reshape(8, 3).tolist()
        waypoints = [[x, y * 0.433, heading * (2 * math.pi / 3)] for x, y, heading in raw]
        if not all(math.isfinite(v) for point in waypoints for v in point):
            raise RuntimeError("model produced nonfinite waypoints")
        metrics = {"seconds": time.monotonic() - started, "history_steps": len(history),
                   "input_tokens": int(batch["input_ids"].shape[-1]),
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        print(json.dumps({"instruction": instruction, "metrics": metrics}), flush=True)
        del inputs, batch
        return {"waypoints": waypoints, "normalized_waypoints": raw, "metrics": metrics}

    # Initialise full-history kernels and their workspace before declaring the service ready.
    buffer = io.BytesIO()
    Image.new("RGB", (400, 400), (127, 127, 127)).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    warmup = predict({"instruction": "Go to the room.", "history": [[encoded] * 4 for _ in range(16)]})
    info.update(allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved(),
                warmup_metrics=warmup["metrics"])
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

    # Serial requests and client-owned bounded history keep workers and episodes isolated.
    HTTPServer.request_queue_size = 128      # simulators waiting for their turn are not turned away
    HTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
