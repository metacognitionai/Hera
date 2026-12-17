"""Serve Uni-NaVid (7B, the public checkpoint uninavid-7b-full-224-video-fps-1-grid-2) on one GPU.

Run it in the environment servers/uninavid/setup.sh builds (torch 2.0.1, transformers 4.31.0), with
--source the authors' checkout (github.com/jzhzhang/Uni-NaVid) that holds model_zoo/eva_vit_g.pth
and the checkpoint folder: the checkpoint names its encoder by a path relative to that folder.

One call is what the authors' evaluation agent does for one inference (NaVid-VLN-CE
agent_uninavid.py): the new RGB frames go through the model's own image processor, the sentence
into its prompt, the video's earlier frames are the features the model kept (online token merging,
run_type=eval), and the answer is sampled at temperature 0.2. The reply is the predicted words
(forward, left, right, stop); what they move is the caller's business (hera_eval/models/navigation/uninavid.py).

A call names its video (`session`); `reset` starts it. The features of the latest eight videos are
kept, so that simulators which share the server do not see each other's history.
Weights are loaded in half precision as the authors load them: about 16 GB of an L4's 23 GB.
"""
from __future__ import annotations

import argparse
import base64
import collections
import io
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

PROMPT = ("Imagine you are a robot programmed for navigation tasks. You have been given a video of historical "
          "observations and an image of the current observation <image>. Your assigned task is: '{}'. Analyze this "
          "series of images to determine your next four actions. The predicted action should be one of the following: "
          "forward, left, right, or stop.")
WORDS = ("forward", "left", "right", "stop")
IMAGE_SIZE = (640, 480)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    cache_home = os.environ.get("XDG_CACHE_HOME") or "~/.cache"
    cache = os.path.expanduser(os.environ.get("HERA_CACHE") or os.path.join(cache_home, "hera-servers"))
    parser.add_argument("--source", type=os.path.abspath, default=os.path.join(cache, "uninavid", "source"))
    parser.add_argument("--model", default="model_zoo/uninavid-7b-full-224-video-fps-1-grid-2")
    parser.add_argument("--temperature", type=float, default=0.2)       # agent_uninavid.py
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18081)
    args = parser.parse_args(argv)
    os.chdir(args.source)
    sys.path.insert(0, args.source)

    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from uninavid.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
    from uninavid.conversation import SeparatorStyle, conv_templates
    from uninavid.mm_utils import KeywordsStoppingCriteria, get_model_name_from_path, tokenizer_image_token
    from uninavid.model.builder import load_pretrained_model

    torch.set_num_threads(4)
    started = time.monotonic()
    tokenizer, model, processor, _context = load_pretrained_model(args.model, None, get_model_name_from_path(args.model))
    model.eval()
    model.config.run_type = "eval"
    core = model.get_model()
    core.initialize_online_inference_nav_feat_cache()

    def ids(word):
        return tokenizer(word, return_tensors="pt").input_ids[0][1:].cuda()
    special = {name: ids(word) for name, word in (
        ("video_start", "<video_special>"), ("video_end", "</video_special>"), ("image_start", "<image_special>"),
        ("image_end", "</image_special>"), ("navigation", "[Navigation]"), ("separator", "<image_sep>"))}
    videos = collections.OrderedDict()          # session -> the features the model keeps of that video
    lock = threading.Lock()
    info = {"model": args.model, "source": args.source, "torch": torch.__version__,
            "transformers": transformers.__version__, "temperature": args.temperature,
            "load_s": time.monotonic() - started, "device": torch.cuda.get_device_name(),
            "image": "640x480 RGB, processed by the checkpoint's own image processor",
            "reply": "the predicted actions, in order: forward, left, right, stop"}

    def predict(data):
        if set(data) != {"instruction", "frames", "session", "reset"}:
            raise ValueError("only instruction, frames, session and reset are accepted")
        instruction, frames, session, reset = data["instruction"], data["frames"], data["session"], data["reset"]
        if not isinstance(instruction, str) or not 1 <= len(instruction) <= 512:
            raise ValueError("invalid instruction")
        if not isinstance(session, str) or not 1 <= len(session) <= 64 or not isinstance(reset, bool):
            raise ValueError("invalid session")
        if not isinstance(frames, list) or not 1 <= len(frames) <= 8:
            raise ValueError("one to eight new frames per call")
        images = []
        for encoded in frames:
            image = Image.open(io.BytesIO(base64.b64decode(encoded, validate=True)))
            if image.size != IMAGE_SIZE or image.mode != "RGB":
                raise ValueError("frames must be 640x480 RGB")
            images.append(np.asarray(image).copy())
        if not reset and session not in videos:
            raise ValueError("unknown session; start it with reset")
        state = (None, None, 1) if reset else videos.pop(session)
        core.feat_cache, core.long_feat_cache, core.weight = state
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        # From here to the decoded words: UniNaVid_Agent.predict_inference of the authors' agent.
        question = PROMPT.format(instruction)
        conv = conv_templates["vicuna_v1"].copy()
        conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + question.replace("<image>", ""))
        conv.append_message(conv.roles[1], None)
        tokens = tokenizer_image_token(conv.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").cuda()
        at = int(torch.where(tokens == IMAGE_TOKEN_INDEX)[0][0])
        input_ids = torch.cat([tokens[:at], special["video_start"], special["separator"], tokens[at:at + 1],
                               special["video_end"], special["image_start"], special["image_end"],
                               special["navigation"], tokens[at + 1:]]).unsqueeze(0)
        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        stopping = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)
        core.new_frames = len(images)
        video = processor.preprocess(np.asarray(images), return_tensors="pt")["pixel_values"].half().cuda()
        with torch.inference_mode():
            model.update_prompt([[question.replace(DEFAULT_IMAGE_TOKEN, "").replace("\n", "")]])
            output_ids = model.generate(input_ids, images=[video], do_sample=True, temperature=args.temperature,
                                        max_new_tokens=32, use_cache=True, stopping_criteria=[stopping])
        text = tokenizer.batch_decode(output_ids[:, input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
        if text.endswith(stop_str):
            text = text[:-len(stop_str)].strip()
        actions = text.split(" ")
        if not actions or any(word not in WORDS for word in actions):
            raise RuntimeError(f"the model did not answer with actions: {text!r}")
        videos[session] = (core.feat_cache, core.long_feat_cache, core.weight)
        while len(videos) > 8:
            videos.popitem(last=False)
        kept = core.feat_cache.shape[0]
        metrics = {"seconds": time.monotonic() - started, "new_frames": len(images), "video_frames": int(kept),
                   "merged_frames": 0 if core.long_feat_cache is None else int(core.long_feat_cache.shape[0]),
                   "input_tokens": int(input_ids.shape[-1]),
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        print(json.dumps({"instruction": instruction, "actions": actions, "metrics": metrics}), flush=True)
        return {"actions": actions, "metrics": metrics}

    # Initialise the kernels before declaring the service ready.
    buffer = io.BytesIO()
    Image.new("RGB", IMAGE_SIZE, (127, 127, 127)).save(buffer, format="PNG")
    grey = base64.b64encode(buffer.getvalue()).decode("ascii")
    try:
        warmup = predict({"instruction": "Go to the room.", "frames": [grey], "session": "warmup", "reset": True})
        warmup = predict({"instruction": "Go to the room.", "frames": [grey, grey], "session": "warmup", "reset": False})
        info["warmup"] = warmup
    except RuntimeError as exc:                 # a grey picture need not be answered with actions
        info["warmup"] = str(exc)
    videos.clear()
    info.update(allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved())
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
                with lock:
                    value = predict(json.loads(self.rfile.read(size)))
            except (ValueError, TypeError, KeyError) as exc:
                return self.reply(400, {"error": str(exc)})
            except Exception:
                import traceback
                traceback.print_exc()
                torch.cuda.empty_cache()
                return self.reply(500, {"error": "model inference failed; see server log"})
            self.reply(200, value)

    # Requests are served one at a time; each video's features are swapped in for its call.
    HTTPServer.request_queue_size = 128      # simulators waiting for their turn are not turned away
    HTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
