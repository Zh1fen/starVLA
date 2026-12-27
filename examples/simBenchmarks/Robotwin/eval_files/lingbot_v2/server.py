"""StarVLA model service for a converted LingBot-VLA v2 checkpoint."""

import argparse
import logging
import random
from pathlib import Path

import numpy as np
import torch
from transformers.modeling_utils import no_init_weights

from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer
from starVLA.model.framework.base_framework import baseframework


class RoboTwinPolicy:
    def __init__(self, model):
        self.model = model

    @torch.inference_mode()
    def predict_action(self, examples, reset=False):
        # The policy is stateless. Each request samples a fresh, complete chunk.
        (sample,) = examples
        result = self.model.predict_action([sample])
        return {"actions": self.model.processor.unnormalize(result["normalized_actions"][0])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    with no_init_weights():
        model = baseframework.from_pretrained(str(args.checkpoint))
    if type(model).__name__ != "LingBotVLA2":
        raise ValueError(f"Expected LingBotVLA2, got {type(model).__name__}")
    model.to(args.device).eval()
    print(f"StarVLA loaded {len(model.state_dict())} tensors from {args.checkpoint}", flush=True)
    WebsocketPolicyServer(
        policy=RoboTwinPolicy(model),
        host="127.0.0.1",
        port=args.port,
        metadata={
            "policy": "lingbot-vla-v2-robotwin",
            "checkpoint": str(args.checkpoint),
            "framework": "LingBotVLA2",
            "cameras": ["head", "left", "right"],
            "chunk_size": model.policy.config.chunk_size,
            "seed": args.seed,
            "device": args.device,
        },
    ).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
