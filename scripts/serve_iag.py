"""Serve the three IAG modes; inter is the default. No weights are bundled."""
import argparse
import json
import logging
import math
from pathlib import Path

def build_options(args):
    if args.num_steps < 1 or not 0 <= args.guidance_steps <= args.num_steps:
        raise ValueError("Require num_steps >= 1 and 0 <= guidance_steps <= num_steps")
    if not all(math.isfinite(x) for x in (args.temperature, args.inter_scale, args.intra_scale)):
        raise ValueError("Temperature and scales must be finite")
    if args.temperature <= 0 or min(args.inter_scale, args.intra_scale) < 0:
        raise ValueError("Temperature must be positive and scales nonnegative")
    return dict(num_steps=args.num_steps,
                hist_img_scale=args.inter_scale if args.method != "intra" else 0.0,
                self_img_scale=args.intra_scale if args.method != "inter" else 0.0,
                guidance_temperature=args.temperature,
                guidance_steps_end=args.guidance_steps, num_cameras=2)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=["inter", "intra", "inter+intra"], default="inter")
    p.add_argument("--checkpoint", help="External OpenPI JAX checkpoint directory or gs:// URI")
    p.add_argument("--config", choices=["pi0_libero", "pi05_libero"], default="pi05_libero")
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--guidance-steps", type=int, default=3)
    p.add_argument("--inter-scale", type=float, default=0.3)
    p.add_argument("--intra-scale", type=float, default=0.1)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    try:
        options = build_options(args)
    except ValueError as error:
        p.error(str(error))
    print(json.dumps({"method": args.method, "config": args.config, "sample_kwargs": options}, indent=2))
    if args.dry_run:
        return
    if not args.checkpoint:
        p.error("--checkpoint is required (weights are not included)")
    if not args.checkpoint.startswith("gs://") and (Path(args.checkpoint) / "model.safetensors").exists():
        p.error("This release implements JAX IAG; a PyTorch/LeRobot checkpoint is not supported")
    from openpi.training import config
    from openpi.policies import policy_config
    from openpi.serving import websocket_policy_server
    policy = policy_config.create_trained_policy(config.get_config(args.config), args.checkpoint,
                                                sample_kwargs=options)
    websocket_policy_server.WebsocketPolicyServer(policy=policy, host=args.host, port=args.port,
                                                 metadata=policy.metadata).serve_forever()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
