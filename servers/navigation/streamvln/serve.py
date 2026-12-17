"""Serve StreamVLN (7B, the public checkpoint StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln) on one GPU.

Model: "StreamVLN: Streaming Vision-and-Language Navigation via SlowFast Context Modeling"
(arXiv 2507.05240), https://github.com/InternRobotics/StreamVLN at e48f6ff. Run it in the
environment setup_streamvln.sh builds (torch 2.1.2, transformers 4.45.1), with --source the
authors' checkout.

One call is one model turn of the authors' VLN-CE evaluation (streamvln/streamvln_eval.py,
`VLNEvaluator.eval_action`, with its defaults num_frames 32, num_future_steps 4, num_history 8):
  the frame the robot sees now goes through the model's own image processor (to 384 x 384) and is
  appended to a running dialogue whose key-value cache is kept; the answer is decoded greedily and
  read as a sequence of the actions forward, left, right and stop (the arrows the model writes).
  Every action of the answer is to be executed, with a frame taken after each. Every 32 steps the
  dialogue starts again, with eight frames sampled evenly from all earlier steps as memory.
The released evaluation also hands the model depth, camera pose and intrinsics, but the released
model never reads them (`StreamVLNForCausalLM.encode_rgbd` uses the images only; the authors' own
real-world agent says "Currently the model does not use voxel pooling. So we only use the rgb").
This server takes RGB frames only and passes none of the three.

Two things here are not the authors':
  * the answer is cut at 128 new tokens (theirs: 10000); an answer is four arrows;
  * actions that would run past a 32-step boundary are not handed out (the released loop restarts
    the dialogue only at a turn that falls exactly on the boundary and fails otherwise). The reply's
    metrics count it (`cut`).

A call names its leg (`session`); `reset` starts it. Request (POST /predict):
  {"instruction": str, "session": str, "reset": bool, "frames": [PNG base64, 640 x 480 RGB]}
`frames` holds one frame per action executed since the last reply, the last being the current one.
Reply: {"actions": ["forward" | "left" | "right" | "stop", ...], "metrics": {...}}
Weights are loaded in bfloat16 as the authors load them.
"""
from __future__ import annotations

import argparse
import base64
import collections
import io
import json
import os
import random
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

IMAGE_SIZE = (640, 480)         # config/vln_r2r.yaml rgb_sensor
WORDS = {"STOP": "stop", "↑": "forward", "←": "left", "→": "right"}
LEGS = 4                        # dialogues kept at once by default (--legs): one per simulator that is mid-leg, about 0.6 GB each
PROMPT = ("<video>\nYou are an autonomous navigation assistant. Your task is to <instruction>. Devise an action "
          "sequence to follow the instruction using the four actions: TURN LEFT (←) or TURN RIGHT (→) by 15 degrees, "
          "MOVE FORWARD (↑) by 25 centimeters, or STOP.")
CONJUNCTIONS = ["you can see ", "in front of you is ", "there is ", "you can spot ", "you are toward the ",
                "ahead of you is ", "in your sight is "]
CHAT_TEMPLATE = ("{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + "
                 "'<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cache_home = os.environ.get("XDG_CACHE_HOME") or "~/.cache"
    cache = os.path.expanduser(os.environ.get("HERA_CACHE") or os.path.join(cache_home, "hera-servers"))
    root = os.path.join(cache, "streamvln")
    parser.add_argument("--source", default=root + "/source")
    parser.add_argument("--model", default=root + "/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln")
    parser.add_argument("--vision-tower", default=root + "/siglip-so400m-patch14-384")
    parser.add_argument("--attention", default="flash_attention_2", choices=["flash_attention_2", "sdpa", "eager"])
    parser.add_argument("--num-frames", type=int, default=32)           # streamvln_eval.py defaults
    parser.add_argument("--num-future-steps", type=int, default=4)
    parser.add_argument("--num-history", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--legs", type=int, default=LEGS)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18083)
    args = parser.parse_args(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")        # everything is read from local folders
    sys.path.insert(0, args.source)
    sys.path.insert(0, os.path.join(args.source, "streamvln"))

    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from model.stream_video_vln import StreamVLNForCausalLM
    from utils.utils import (DEFAULT_IMAGE_TOKEN, DEFAULT_MEMORY_TOKEN, DEFAULT_VIDEO_TOKEN, IMAGE_TOKEN_INDEX,
                             MEMORY_TOKEN_INDEX)

    torch.set_num_threads(4)
    started = time.monotonic()
    # As streamvln_eval.py `eval`; the vision tower is named by a local folder instead of its hub name.
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, model_max_length=4096, padding_side="right")
    config = transformers.AutoConfig.from_pretrained(args.model)
    config.mm_vision_tower = args.vision_tower
    model = StreamVLNForCausalLM.from_pretrained(args.model, attn_implementation=args.attention,
                                                 torch_dtype=torch.bfloat16, config=config, low_cpu_mem_usage=False)
    model.model.num_history = args.num_history
    model.requires_grad_(False)
    model.to("cuda")
    model.eval()
    model.reset(1)
    processor = model.get_vision_tower().image_processor
    tokenizer.add_tokens(["<image>"], special_tokens=True)
    tokenizer.add_tokens(["<memory>"], special_tokens=True)
    tokenizer.chat_template = CHAT_TEMPLATE
    image_token, memory_token = tokenizer.convert_tokens_to_ids("<image>"), tokenizer.convert_tokens_to_ids("<memory>")
    pattern = re.compile("|".join(re.escape(word) for word in WORDS))
    choose = random.Random(0)
    legs = collections.OrderedDict()            # session -> that leg's dialogue
    lock = threading.Lock()
    info = {"model": args.model, "source": args.source, "torch": torch.__version__,
            "transformers": transformers.__version__, "attention": args.attention,
            "num_frames": args.num_frames, "num_history": args.num_history, "max_new_tokens": args.max_new_tokens,
            "load_s": time.monotonic() - started, "device": torch.cuda.get_device_name(),
            "image": "640x480 RGB, resized to 384x384 by the model's own image processor",
            "reply": "the predicted actions, in order: forward, left, right, stop"}

    def tokens(sources, add_system):
        """`VLNEvaluator.preprocess_qwen` for one dialogue turn."""
        prompt = choose.choice(CONJUNCTIONS) + DEFAULT_IMAGE_TOKEN
        sources[0]["value"] = (sources[0]["value"] + f" {prompt}.") if sources[0]["value"] else f"{prompt}."
        ids = []
        if add_system:
            ids += tokenizer.apply_chat_template([{"role": "system", "content": "You are a helpful assistant."}])
        for turn in sources:
            role = {"human": "user", "gpt": "assistant"}[turn["from"]]
            ids += tokenizer.apply_chat_template([{"role": role, "content": turn["value"]}])
        ids = [IMAGE_TOKEN_INDEX if i == image_token else MEMORY_TOKEN_INDEX if i == memory_token else i for i in ids]
        return torch.tensor([ids], dtype=torch.long), sources[0]["value"]

    def fresh():
        return {"step": 0, "rgb": [], "time_ids": [], "output_ids": None, "past": None, "cache": dict(), "curr_t": 0,
                "handed": 0, "cut": 0}

    def predict(data):
        if set(data) != {"instruction", "frames", "session", "reset"}:
            raise ValueError("only instruction, frames, session and reset are accepted")
        instruction, frames, session, reset = data["instruction"], data["frames"], data["session"], data["reset"]
        if not isinstance(instruction, str) or not 1 <= len(instruction) <= 512:
            raise ValueError("invalid instruction")
        if not isinstance(session, str) or not 1 <= len(session) <= 64 or not isinstance(reset, bool):
            raise ValueError("invalid session")
        if not isinstance(frames, list) or not 1 <= len(frames) <= args.num_frames:
            raise ValueError("one frame per executed action")
        images = []
        for encoded in frames:
            image = Image.open(io.BytesIO(base64.b64decode(encoded, validate=True)))
            if image.size != IMAGE_SIZE or image.mode != "RGB":
                raise ValueError("frames must be 640x480 RGB")
            images.append(processor.preprocess(images=image.convert("RGB"), return_tensors="pt")["pixel_values"][0])
        if not reset and session not in legs:
            raise ValueError("unknown session; start it with reset")
        leg = fresh() if reset else legs[session]
        if len(images) != (1 if reset else leg["handed"]):
            raise ValueError(f"expected one frame per action handed out ({1 if reset else leg['handed']}), got {len(images)}")
        legs.pop(session, None)
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        # From here to the parsed actions: the body of `while not env.episode_over` in eval_action.
        for image in images:
            if not reset:
                leg["step"] += 1                        # an action was executed before this frame
                if leg["step"] % args.num_frames == 0:
                    leg.update(output_ids=None, past=None, time_ids=[], cache=dict(), curr_t=0)
            leg["time_ids"].append(leg["step"])
            leg["rgb"].append(image)
        step = leg["step"]
        if leg["output_ids"] is None:
            text = PROMPT
            if step != 0:
                text += f" These are your historical observations {DEFAULT_MEMORY_TOKEN}."
            text = text.replace(DEFAULT_VIDEO_TOKEN + "\n", "").replace("<instruction>.", instruction)
            input_ids, said = tokens([{"from": "human", "value": text}, {"from": "gpt", "value": ""}], True)
        else:
            input_ids, said = tokens([{"from": "human", "value": ""}, {"from": "gpt", "value": ""}], False)
            input_ids = torch.cat([leg["output_ids"], input_ids.to(leg["output_ids"].device)], dim=1)
        views = leg["rgb"][-1:]
        if step != 0 and step % args.num_frames == 0:
            first = leg["time_ids"][0]
            views = leg["rgb"][slice(0, first, first // args.num_history)] + views
        model.cache[0], model.curr_t[0] = leg["cache"], leg["curr_t"]
        outputs = model.generate(inputs=input_ids.cuda(), images=torch.stack(views).unsqueeze(0).cuda().to(torch.bfloat16),
                                 depths=None, poses=None, intrinsics=None, env_id=0, time_ids=[leg["time_ids"]],
                                 task_type=[0], do_sample=False, num_beams=1, max_new_tokens=args.max_new_tokens,
                                 use_cache=True, return_dict_in_generate=True, past_key_values=leg["past"])
        leg.update(output_ids=outputs.sequences, past=outputs.past_key_values, cache=model.cache[0], curr_t=model.curr_t[0])
        model.cache[0], model.curr_t[0] = dict(), 0
        answer = tokenizer.batch_decode(outputs.sequences, skip_special_tokens=False)[0].strip()
        actions = [WORDS[word] for word in pattern.findall(answer)] or ["stop"]     # theirs: no action is a stop
        executed = actions[:actions.index("stop")] if "stop" in actions else actions
        room = args.num_frames - step % args.num_frames         # steps left before the dialogue starts again
        if len(executed) > room:
            actions, executed = executed[:room], executed[:room]
            leg["cut"] += 1
        leg["handed"] = len(executed)
        legs[session] = leg
        while len(legs) > args.legs:
            legs.popitem(last=False)
        metrics = {"seconds": time.monotonic() - started, "new_frames": len(images), "step": step,
                   "memory_frames": len(views) - 1, "new_dialogue": said.startswith("You are"), "answer": answer,
                   "new_tokens": int(outputs.sequences.shape[1]), "cut": leg["cut"],
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        print(json.dumps({"instruction": instruction, "said": said if metrics["new_dialogue"] else None,
                          "actions": actions, "metrics": metrics}, ensure_ascii=False), flush=True)
        return {"actions": actions, "metrics": metrics}

    # Initialise the kernels before declaring the service ready.
    buffer = io.BytesIO()
    Image.new("RGB", IMAGE_SIZE, (127, 127, 127)).save(buffer, format="PNG")
    grey = base64.b64encode(buffer.getvalue()).decode("ascii")
    warmup = predict({"instruction": "Go to the room.", "frames": [grey], "session": "warmup", "reset": True})
    if legs["warmup"]["handed"]:
        warmup = predict({"instruction": "Go to the room.", "frames": [grey] * legs["warmup"]["handed"],
                          "session": "warmup", "reset": False})
    info["warmup"] = warmup
    legs.clear()
    torch.cuda.empty_cache()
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
            except ValueError as exc:
                return self.reply(400, {"error": str(exc)})
            except Exception:
                import traceback
                traceback.print_exc()
                torch.cuda.empty_cache()
                return self.reply(500, {"error": "model inference failed; see server log"})
            self.reply(200, value)

    # Requests are served one at a time; each leg's dialogue is swapped in for its call.
    HTTPServer.request_queue_size = 128      # simulators waiting for their turn are not turned away
    HTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
