from __future__ import annotations

import argparse
import time

from stable_baselines3 import SAC

from .config import load_config
from .env import XaiSacAirSimEnv
from .live_explain import LiveExplanationClient, make_explanation_sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a trained SAC policy with integrated-gradients explanations.")
    parser.add_argument("--config", default="configs/xai_sac_airsim.yaml")
    parser.add_argument("--model", required=True, help="Path to SAC model zip.")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--no-visuals", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    env = XaiSacAirSimEnv(config)
    model = SAC.load(args.model, device=args.device)
    live_explain = LiveExplanationClient(
        model_path=args.model,
        device=args.device,
        explain_config=config.explain,
        feature_names=env.feature_names,
        grid_shape=env.depth_grid_shape,
        max_depth_m=config.environment.max_depth_meters,
    )
    live_explain.start()

    try:
        for _ in range(args.episodes):
            obs, _ = env.reset()
            last_loop_time = time.perf_counter()
            done = False
            while not done:
                loop_time = time.perf_counter()
                loop_dt = loop_time - last_loop_time
                last_loop_time = loop_time
                control_hz = 1.0 / loop_dt if loop_dt > 0.0 else 0.0

                action, _ = model.predict(obs, deterministic=True)
                depth_image = env.last_depth_raw_m if env.last_depth_raw_m is not None else env.last_depth_m
                live_explain.send(
                    make_explanation_sample(
                        step=env.step_count,
                        observation=obs,
                        action=action,
                        depth_image=depth_image,
                        control_hz=control_hz,
                    )
                )

                obs, _, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
    finally:
        live_explain.close()
        env.close()


if __name__ == "__main__":
    main()
