"""Serve the GR00T N1.7 DROID checkpoint on the worker GPU, over the OpenPI websocket protocol.

One request is what `hera_eval/models/manipulation/gr00t.py` sends: two images, the joint angles, the gripper closure,
the flange pose (`eef_9d`) and the sentence. The reply is `{"actions": (40, 8)}`: per step seven
absolute joint angles (rad) and the gripper closure, as the checkpoint's own processor decodes
them (normalisation undone with its statistics, the relative joint positions added to the state).
"""
import argparse
import threading
import time
import traceback

import msgpack
import numpy as np
import torch
from websockets.sync.server import serve

from gr00t.policy.gr00t_policy import Gr00tPolicy

TAG = "OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT"


def pack(value) -> bytes:
    def lower(x):
        if isinstance(x, np.ndarray):
            return {b"__ndarray__": True, b"data": x.tobytes(), b"dtype": x.dtype.str, b"shape": x.shape}
        if isinstance(x, np.generic):
            return {b"__npgeneric__": True, b"data": x.item(), b"dtype": x.dtype.str}
        return x
    return msgpack.packb(value, default=lower)


def unpack(frame: bytes):
    def lift(x):
        if b"__ndarray__" in x:
            return np.ndarray(buffer=x[b"data"], dtype=np.dtype(x[b"dtype"]), shape=x[b"shape"]).copy()
        if b"__npgeneric__" in x:
            return np.dtype(x[b"dtype"]).type(x[b"data"])
        return x
    return msgpack.unpackb(frame, object_hook=lift)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("the GR00T server needs the worker GPU")
    policy = Gr00tPolicy(embodiment_tag=TAG, model_path=args.checkpoint, device="cuda:0")
    config = policy.get_modality_config()
    language = config["language"].modality_keys[0]
    if len(config["video"].delta_indices) != 1 or len(config["state"].delta_indices) != 1:
        raise RuntimeError("this server sends one frame and one state per request")
    metadata = {"checkpoint": "nvidia/GR00T-N1.7-DROID", "checkpoint_revision": args.checkpoint.rstrip("/").split("/")[-1],
                "isaac_gr00t_revision": args.revision, "embodiment_tag": TAG,
                "video_keys": list(config["video"].modality_keys), "state_keys": list(config["state"].modality_keys),
                "action_keys": list(config["action"].modality_keys), "action_steps": len(config["action"].delta_indices)}

    one_at_a_time = threading.Lock()     # each simulator has its own connection thread; the model is not reentrant

    def infer(sent):
        observation = {
            "video": {"exterior_image_1_left": np.asarray(sent["observation/exterior_image_1_left"], dtype=np.uint8)[None, None],
                      "wrist_image_left": np.asarray(sent["observation/wrist_image_left"], dtype=np.uint8)[None, None]},
            "state": {key: np.asarray(sent[f"observation/{key}"], dtype=np.float32)[None, None]
                      for key in config["state"].modality_keys},
            "language": {language: [[str(sent["prompt"])]]}}
        began = time.time()
        with one_at_a_time:
            action, _ = policy.get_action(observation)
        took = time.time() - began
        joints, gripper = np.asarray(action["joint_position"])[0], np.asarray(action["gripper_position"])[0]
        return {"actions": np.concatenate([joints, gripper.reshape(len(joints), -1)[:, :1]], axis=1).astype(np.float32),
                "server_timing": {"infer_ms": 1000.0 * took}}

    def client(connection):
        connection.send(pack(metadata))
        try:
            for frame in connection:
                connection.send(pack(infer(unpack(frame))))
        except Exception:                               # OpenPI: the traceback as text, then close with 1011
            connection.send(traceback.format_exc())
            connection.close(code=1011, reason="Internal server error")

    print(f"serving {metadata} on 127.0.0.1:{args.port}", flush=True)
    with serve(client, "127.0.0.1", args.port, max_size=None, compression=None) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
