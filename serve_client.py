"""Drive an environment through the MLflow REST scoring server.

Start the server in another terminal first (from the repo root, venv active):

    # PowerShell
    $env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
    mlflow models serve -m "models:/cartpole-policy@champion" --env-manager local -h 127.0.0.1 -p 5001

Then:

    python serve_client.py                 # play 3 episodes, one POST /invocations per step

Every action comes from the HTTP endpoint, the same way an external service
would use the registered policy.
"""

from __future__ import annotations

import argparse

import numpy as np
import requests

import common

import gymnasium as gym


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(common.DEFAULT_CONFIG))
    ap.add_argument("--url", default="http://127.0.0.1:5001")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2024)
    args = ap.parse_args()

    cfg = common.load_config(args.config)
    env_id, columns = cfg["env"]["id"], cfg["env"]["observation_names"]
    session = requests.Session()
    print("GET /ping ->", session.get(f"{args.url}/ping", timeout=5).status_code)

    # one batched request first, like the original lab's /invocations example
    env = gym.make(env_id)
    batch = [env.reset(seed=s)[0].tolist() for s in range(5)]
    payload = {"dataframe_split": {"columns": columns, "data": batch}, "params": {"deterministic": True}}
    resp = session.post(f"{args.url}/invocations", json=payload, timeout=10)
    resp.raise_for_status()
    print("POST /invocations (5 observations) ->", resp.json())

    rewards = []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed if ep == 0 else None)
        total, done = 0.0, False
        while not done:
            payload = {"dataframe_split": {"columns": columns, "data": [obs.tolist()]}}
            action = int(session.post(f"{args.url}/invocations", json=payload, timeout=10).json()["predictions"][0])
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            done = terminated or truncated
        rewards.append(total)
        print(f"  episode {ep + 1}: reward {total:.0f}")
    env.close()
    print(f"Mean reward via REST over {args.episodes} episodes: {np.mean(rewards):.1f} +/- {np.std(rewards):.1f}")


if __name__ == "__main__":
    main()
