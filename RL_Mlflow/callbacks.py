"""Custom Stable-Baselines3 -> MLflow logging.

SB3 has no MLflow autolog integration, so this module is the hand-written
equivalent of `mlflow.autolog()` from the original lab:

* `MlflowEpisodeCallback` logs every finished training episode
  (episode_reward, episode_length, rolling mean reward) with step=timestep,
  which the MLflow UI draws as learning curves.
* `MlflowOutputFormat` plugs into SB3's own logger, so SB3's internal stats
  (train/loss, train/entropy_loss, rollout/exploration_rate, time/fps, ...)
  land in MLflow as well.

Both write through a shared `MetricBuffer` that batches points into
`MlflowClient.log_batch` calls. Logging one metric per call against SQLite
would cost a DB transaction per point and slow training down noticeably.
"""

from __future__ import annotations

import time
from collections import deque

import numpy as np
from mlflow import MlflowClient
from mlflow.entities import Metric
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import KVWriter, Logger

MAX_BATCH = 1000  # MLflow's per-request metric limit for log_batch


class MetricBuffer:
    """Collects metric points and writes them to one run in batches."""

    def __init__(self, run_id: str, client: MlflowClient | None = None, flush_every: int = 500):
        self.run_id = run_id
        self.client = client or MlflowClient()
        self.flush_every = flush_every
        self._points: list[Metric] = []
        self.n_logged = 0

    def add(self, key: str, value: float, step: int) -> None:
        self._points.append(Metric(key, float(value), int(time.time() * 1000), int(step)))
        if len(self._points) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        while self._points:
            chunk, self._points = self._points[:MAX_BATCH], self._points[MAX_BATCH:]
            self.client.log_batch(self.run_id, metrics=chunk)
            self.n_logged += len(chunk)


class MlflowEpisodeCallback(BaseCallback):
    """Logs per-episode reward/length and a rolling mean reward, step = timestep.

    Relies on the Monitor wrapper (added by `make_vec_env`), which puts an
    `episode` dict into `info` when an episode ends. Works for on-policy (PPO)
    and off-policy (DQN) algorithms and any number of parallel envs.
    """

    def __init__(self, buffer: MetricBuffer, rolling_window: int = 20, verbose: int = 0):
        super().__init__(verbose)
        self.buffer = buffer
        self.rolling_window = rolling_window
        self.rolling_key = f"rolling_mean_reward_{rolling_window}"
        self._recent: deque[float] = deque(maxlen=rolling_window)
        # Kept in memory for the learning-curve PNG: (timestep, reward, length, rolling mean)
        self.history: list[tuple[int, float, int, float]] = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            episode = info.get("episode")
            if episode is None:
                continue
            reward, length = float(episode["r"]), int(episode["l"])
            self._recent.append(reward)
            rolling = float(np.mean(self._recent))
            step = self.num_timesteps
            self.buffer.add("episode_reward", reward, step)
            self.buffer.add("episode_length", length, step)
            self.buffer.add(self.rolling_key, rolling, step)
            self.history.append((step, reward, length, rolling))
        return True

    def _on_training_end(self) -> None:
        self.buffer.flush()

    @property
    def final_rolling_mean(self) -> float:
        return float(np.mean(self._recent)) if self._recent else float("nan")


class MlflowOutputFormat(KVWriter):
    """SB3 logger output that forwards numeric key/values to MLflow."""

    def __init__(self, buffer: MetricBuffer):
        self.buffer = buffer

    def write(self, key_values: dict, key_excluded: dict, step: int = 0) -> None:
        for key, value in key_values.items():
            excluded = key_excluded.get(key)
            if excluded is not None and "mlflow" in excluded:
                continue
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
                continue
            self.buffer.add(key, value, step)

    def close(self) -> None:
        self.buffer.flush()


def mlflow_sb3_logger(buffer: MetricBuffer) -> Logger:
    """An SB3 Logger whose only output is MLflow (pass to `model.set_logger`)."""
    return Logger(folder=None, output_formats=[MlflowOutputFormat(buffer)])
