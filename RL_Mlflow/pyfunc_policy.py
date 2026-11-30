"""Generic MLflow pyfunc wrapper around a trained Stable-Baselines3 policy.

Logged with MLflow's "models from code" pattern: train.py passes the path of
this file as `python_model`, MLflow copies the file into every logged model and
runs it at load time (`set_model` below tells MLflow which object to use). No
pickled Python object is involved, and the registered model is self-contained:
`mlflow.pyfunc.load_model(...)` works without this repository on the path.

Input:  a pandas DataFrame, one row per observation and one named column per
        observation dimension (the model signature enforces the column names).
Output: a 1-D int64 numpy array with one action per row.
Params: `deterministic` (bool, default True).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import mlflow.pyfunc
from mlflow.models import set_model


class SB3PolicyModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        import stable_baselines3

        config = context.model_config
        algo_cls = getattr(stable_baselines3, config["algorithm"])
        self.policy = algo_cls.load(context.artifacts["sb3_model"], device="cpu")
        self.observation_names = config["observation_names"]

    def predict(self, context, model_input: pd.DataFrame, params: dict | None = None) -> np.ndarray:
        deterministic = bool((params or {}).get("deterministic", True))
        obs = model_input[self.observation_names].to_numpy(dtype=np.float32)
        actions, _ = self.policy.predict(obs, deterministic=deterministic)
        return np.asarray(actions, dtype=np.int64).reshape(-1)


set_model(SB3PolicyModel())
