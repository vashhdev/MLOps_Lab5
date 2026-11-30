"""Load the registered champion policy through MLflow pyfunc and replay it.

    python evaluate.py                                   # models:/cartpole-policy@champion
    python evaluate.py --model-uri models:/cartpole-policy/1
    python evaluate.py --model-uri runs:/<run_id>/policy  # any logged run

Nothing from training is needed: the weights, the wrapper code and the
environment id all come from the registry, which is the point. The script
uses only mlflow, gymnasium, numpy, pandas and imageio.
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import common  # sets MLFLOW_DISABLE_AGENT_HINT before mlflow is imported

import gymnasium as gym
import mlflow
from mlflow import MlflowClient

warnings.filterwarnings("ignore", category=UserWarning)


def describe_alias(client: MlflowClient, model_uri: str) -> None:
    """Print which registry version an alias URI resolves to."""
    if not model_uri.startswith("models:/") or "@" not in model_uri:
        return
    name, alias = model_uri[len("models:/"):].split("@", 1)
    mv = client.get_model_version_by_alias(name, alias)
    print(f"{model_uri} -> version {mv.version}  (source run {mv.run_id})")
    for key in ["algorithm", "config_id", "seed", "eval_mean_reward", "eval_std_reward", "promotion_decision"]:
        if key in mv.tags:
            print(f"  {key:<20} {mv.tags[key]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(common.DEFAULT_CONFIG))
    ap.add_argument("--model-uri", default=None, help="default: models:/<model_name>@<champion_alias>")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2024, help="seed of the first episode (others follow from it)")
    ap.add_argument("--gif", default=None, help="default: <results_dir>/champion_replay.gif")
    args = ap.parse_args()

    cfg = common.load_config(args.config)
    args.gif = args.gif or str(common.results_dir(cfg) / "champion_replay.gif")
    common.setup_mlflow(cfg, create=False)
    client = MlflowClient()
    reg = cfg["registry"]
    model_uri = args.model_uri or f"models:/{reg['model_name']}@{reg['champion_alias']}"

    describe_alias(client, model_uri)
    model = mlflow.pyfunc.load_model(model_uri)
    model_config = model.model_config
    env_id = model_config["env_id"]
    columns = model_config["observation_names"]
    print(f"Loaded pyfunc model: {model_config['algorithm']} policy for {env_id}")
    print(f"Input schema : {model.metadata.get_input_schema()}")

    # ---- online: one pyfunc call per environment step
    env = gym.make(env_id)
    rewards, visited = [], []
    t0 = time.perf_counter()
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed if ep == 0 else None)
        total, done = 0.0, False
        while not done:
            visited.append(obs)
            action = int(model.predict(pd.DataFrame([obs], columns=columns, dtype=np.float64))[0])
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            done = terminated or truncated
        rewards.append(total)
        print(f"  episode {ep + 1:>2}: reward {total:6.1f}")
    env.close()
    print(f"\nMean reward over {args.episodes} episodes: {np.mean(rewards):.1f} +/- {np.std(rewards):.1f}"
          f"   ({time.perf_counter() - t0:.1f}s)")

    # ---- batch: score every visited observation in one call (the batch-inference step of the original lab)
    batch = pd.DataFrame(np.array(visited, dtype=np.float64), columns=columns)
    actions = model.predict(batch)
    counts = np.bincount(actions)
    print(f"Batch inference: {len(batch)} observations in one predict() call, "
          f"action counts {dict(enumerate(counts.tolist()))}")

    # ---- fresh GIF of the champion
    gif_path = Path(args.gif)
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    g = cfg["gif"]
    gif_reward, gif_len, _ = common.record_episode_gif(
        lambda o: int(model.predict(pd.DataFrame([o], columns=columns, dtype=np.float64))[0]),
        env_id, gif_path, seed=args.seed, max_steps=int(g["max_steps"]),
        frame_skip=int(g["frame_skip"]), downscale=int(g["downscale"]), fps=int(g["fps"]),
    )
    print(f"GIF saved    : {gif_path}  (episode reward {gif_reward:.0f}, {gif_len} steps)")

    # ---- the pinned environment that travels with the registered model
    req_file = mlflow.pyfunc.get_model_dependencies(model_uri)
    print(f"Model requirements ({Path(req_file).name}): "
          + ", ".join(Path(req_file).read_text(encoding="utf-8").split()))


if __name__ == "__main__":
    main()
