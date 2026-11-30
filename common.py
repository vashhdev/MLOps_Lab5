"""Shared helpers: config loading, MLflow tracking setup, GIF recording, plot style."""

from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import platform
import subprocess
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

import mlflow
from mlflow import MlflowClient

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_DIR / "config.yaml"


# --------------------------------------------------------------------------- config


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = str(path.resolve())
    return cfg


def results_dir(cfg: dict) -> Path:
    return PROJECT_DIR / cfg.get("results_dir", "results")


def resolve_tracking_uri(uri: str) -> str:
    """Make a relative sqlite URI absolute, relative to this project folder.

    `sqlite:///mlflow.db` then points at <repo root>/mlflow.db no matter which
    directory the scripts are launched from, which is also the file that
    `mlflow ui --backend-store-uri sqlite:///mlflow.db` opens from the repo root.
    """
    prefix = "sqlite:///"
    if uri.startswith(prefix):
        db_path = Path(uri[len(prefix):])
        if not db_path.is_absolute():
            return prefix + (PROJECT_DIR / db_path).resolve().as_posix()
    return uri


def setup_mlflow(cfg: dict, create: bool = True) -> str:
    """Point MLflow at the SQLite backend and return the experiment id."""
    uri = resolve_tracking_uri(cfg["tracking_uri"])
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)

    name = cfg["experiment_name"]
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        if not create:
            raise SystemExit(f"Experiment '{name}' not found in {uri}. Run train.py first.")
        artifact_root = (PROJECT_DIR / cfg.get("artifact_location", "mlruns")).resolve()
        exp_id = mlflow.create_experiment(
            name,
            artifact_location=artifact_root.as_uri(),
            tags={"env": cfg["env"]["id"], "project": "MLOps_Lab5"},
        )
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


def latest_sweep_parent(client: MlflowClient, exp_id: str):
    runs = client.search_runs(
        [exp_id],
        filter_string="tags.run_type = 'sweep_parent'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise SystemExit("No sweep parent run found. Run train.py first.")
    return runs[0]


# --------------------------------------------------------------------------- provenance


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode != 0:
            return None
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def library_versions() -> dict[str, str]:
    import gymnasium
    import stable_baselines3
    import torch

    return {
        "python": platform.python_version(),
        "mlflow": mlflow.__version__,
        "stable_baselines3": stable_baselines3.__version__,
        "gymnasium": gymnasium.__version__,
        "torch": torch.__version__,
        "numpy": np.__version__,
    }


def config_id(algo: str, grid_values: dict) -> str:
    """Stable id shared by all seeds of one hyperparameter config."""
    parts = [f"{k}={grid_values[k]:g}" if isinstance(grid_values[k], float) else f"{k}={grid_values[k]}"
             for k in sorted(grid_values)]
    return f"{algo}|" + "|".join(parts)


# --------------------------------------------------------------------------- GIF


def record_episode_gif(
    act: Callable[[np.ndarray], int],
    env_id: str,
    path: str | Path,
    seed: int = 42,
    max_steps: int = 500,
    frame_skip: int = 2,
    downscale: int = 2,
    fps: int = 25,
) -> tuple[float, int, list[np.ndarray]]:
    """Play one episode with `act(obs) -> action`, save it as a GIF.

    Returns (episode_reward, episode_length, observations).
    """
    import gymnasium as gym
    import imageio

    env = gym.make(env_id, render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    frames, observations = [], []
    total, steps = 0.0, 0
    try:
        for steps in range(1, max_steps + 1):
            if (steps - 1) % frame_skip == 0:
                frames.append(env.render()[::downscale, ::downscale])
            observations.append(np.asarray(obs))
            obs, reward, terminated, truncated, _ = env.step(act(obs))
            total += float(reward)
            if terminated or truncated:
                break
        frames.append(env.render()[::downscale, ::downscale])
    finally:
        env.close()
    # imageio >= 2.28 (pillow plugin): duration is milliseconds per frame.
    imageio.mimsave(path, frames, duration=1000 / fps, loop=0)
    return total, steps, observations


# --------------------------------------------------------------------------- plotting

# Categorical slots 1-2 of the reference palette (validated light-mode, CVD-safe).
ALGO_COLORS = {"PPO": "#257de0", "DQN": "#f47230"}
_EXTRA_COLORS = ["#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def algo_color(algo: str) -> str:
    if algo not in ALGO_COLORS:
        ALGO_COLORS[algo] = _EXTRA_COLORS[(len(ALGO_COLORS) - 2) % len(_EXTRA_COLORS)]
    return ALGO_COLORS[algo]


def apply_plot_style() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelcolor": INK_2,
            "ytick.labelcolor": INK_2,
            "legend.frameon": False,
            "legend.labelcolor": INK_2,
            "lines.linewidth": 2,
            "savefig.dpi": 130,
            "savefig.bbox": "tight",
        }
    )
