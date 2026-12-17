"""Serve the verified OpenPI checkpoint on the selected worker GPU."""
import argparse

import jax
from openpi.policies import policy_config
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.training import config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    if not any(device.platform == "gpu" for device in jax.devices()):
        raise RuntimeError("OpenPI requires an available JAX CUDA device")
    policy = policy_config.create_trained_policy(config.get_config("pi05_droid"), args.checkpoint)
    metadata = {**(policy.metadata or {}), "checkpoint": "pi05_droid",
                "source": "gs://openpi-assets/checkpoints/pi05_droid", "openpi_revision": args.revision}
    WebsocketPolicyServer(policy, host="127.0.0.1", port=args.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    main()
