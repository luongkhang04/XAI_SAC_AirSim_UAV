from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

from .config import load_config
from .env import XaiSacAirSimEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained SAC AirSim policy.")
    parser.add_argument("--config", default="configs/xai_sac_airsim.yaml")
    parser.add_argument("--model", required=True, help="Path to SAC model zip.")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default=None, help="Optional JSON metrics output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    env = XaiSacAirSimEnv(config)
    model = SAC.load(args.model, device=args.device)
    episode_results: list[dict[str, float | bool | int]] = []

    try:
        for episode in range(args.episodes):
            obs, _ = env.reset()
            done = False
            total_reward = 0.0
            steps = 0
            success = False
            crashed = False
            timeout = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                steps += 1
                done = terminated or truncated
                success = bool(info["is_success"])
                crashed = bool(info["is_crash"])
                timeout = bool(info["is_timeout"])

            result = {
                "episode": episode,
                "reward": total_reward,
                "steps": steps,
                "success": success,
                "crashed": crashed,
                "timeout": timeout,
            }
            episode_results.append(result)
            print(json.dumps(result))
    finally:
        env.close()

    summary = {
        "episodes": len(episode_results),
        "success_rate": float(np.mean([r["success"] for r in episode_results])) if episode_results else 0.0,
        "crash_rate": float(np.mean([r["crashed"] for r in episode_results])) if episode_results else 0.0,
        "mean_reward": float(np.mean([r["reward"] for r in episode_results])) if episode_results else 0.0,
        "mean_steps": float(np.mean([r["steps"] for r in episode_results])) if episode_results else 0.0,
    }
    print(json.dumps({"summary": summary}, indent=2))

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps({"summary": summary, "episodes": episode_results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
