"""Run the RL hyperparameter sweep with MLflow tracking, then update the registry.

    python train.py                          # full sweep from config.yaml
    python train.py --total-timesteps 5000   # quick smoke test
    python train.py --algos PPO              # only one algorithm

Layout in MLflow:
    parent run  (one per sweep, tags.run_type = sweep_parent)
      +- child run per (algorithm, hyperparameter config, seed)
           params   : algorithm, env, every hyperparameter, seed, timesteps, library versions
           metrics  : episode_reward / episode_length / rolling mean (step = timestep),
                      SB3 internals (train/*, rollout/*, time/*),
                      eval_mean_reward, eval_std_reward, train_time_s, ...
           artifacts: agent.gif, learning_curve.png, sb3_model/model.zip, policy (pyfunc model)
"""

from __future__ import annotations

import argparse
import inspect
import itertools
import json
import tempfile
import time
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

import common  # sets MLFLOW_DISABLE_AGENT_HINT before mlflow is imported

import gymnasium as gym
import mlflow
import stable_baselines3
import torch
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.utils import set_random_seed

from callbacks import MetricBuffer, MlflowEpisodeCallback, mlflow_sb3_logger

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# "Models from code": this file defines the pyfunc wrapper and is copied into every logged model.
PYFUNC_CODE = str(common.PROJECT_DIR / "pyfunc_policy.py")
SHORT_NAMES = {"learning_rate": "lr", "gamma": "g", "n_steps": "ns", "buffer_size": "buf", "batch_size": "bs"}
# Constructor arguments that are not hyperparameters (or are logged separately).
NOT_HPARAMS = {
    "self", "policy", "env", "seed", "device", "verbose", "tensorboard_log", "_init_setup_model",
    "replay_buffer_class", "replay_buffer_kwargs", "rollout_buffer_class", "rollout_buffer_kwargs",
    "stats_window_size", "monitor_wrapper",
}


# --------------------------------------------------------------------------- sweep grid


def expand_sweep(cfg: dict, algos: list[str] | None, timesteps_override: int | None) -> list[dict]:
    jobs = []
    for algo, spec in cfg["algorithms"].items():
        if not spec.get("enabled", True) or (algos and algo not in algos):
            continue
        grid = spec.get("grid", {})
        keys = sorted(grid)
        for values in itertools.product(*(grid[k] for k in keys)):
            grid_values = dict(zip(keys, values))
            for seed in cfg["seeds"]:
                jobs.append(
                    {
                        "algo": algo,
                        "grid_values": grid_values,
                        "hparams": {**spec.get("fixed", {}), **grid_values},
                        "seed": int(seed),
                        "total_timesteps": int(timesteps_override or spec["total_timesteps"]),
                        "n_envs": int(spec.get("n_envs", 1)),
                        "log_interval": int(spec.get("log_interval", 1)),
                    }
                )
    return jobs


def run_name(job: dict) -> str:
    parts = [f"{SHORT_NAMES.get(k, k)}{v:g}" if isinstance(v, float) else f"{SHORT_NAMES.get(k, k)}{v}"
             for k, v in sorted(job["grid_values"].items())]
    return "-".join([job["algo"], *parts, f"s{job['seed']}"])


def resolved_hparams(algo_cls, hparams: dict) -> dict:
    """Constructor defaults overlaid with our settings = every hyperparameter the run used."""
    params = {}
    for name, p in inspect.signature(algo_cls.__init__).parameters.items():
        if name in NOT_HPARAMS or p.default is inspect.Parameter.empty:
            continue
        params[name] = p.default
    params.update(hparams)
    return params


def pinned_requirements() -> list[str]:
    """Explicit pip requirements for the pyfunc model (also skips MLflow's slow inference step)."""
    reqs = []
    for dist in ["mlflow", "stable-baselines3", "gymnasium", "torch", "numpy", "pandas", "cloudpickle"]:
        try:
            reqs.append(f"{dist}=={version(dist)}")
        except PackageNotFoundError:
            reqs.append(dist)
    return reqs


# --------------------------------------------------------------------------- plots


def plot_learning_curve(history, title: str, color: str, threshold: float | None, window: int, path: Path) -> None:
    import matplotlib.pyplot as plt

    steps = [h[0] for h in history]
    rewards = [h[1] for h in history]
    rolling = [h[3] for h in history]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(steps, rewards, color=color, alpha=0.25, linewidth=1, label="episode reward")
    ax.plot(steps, rolling, color=color, linewidth=2, label=f"rolling mean ({window} episodes)")
    if threshold is not None:
        ax.axhline(threshold, color=common.INK_2, linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate(f"solved ({threshold:g})", xy=(0, threshold), xytext=(4, 4),
                    textcoords="offset points", color=common.INK_2, fontsize=9)
    ax.set_title(title)
    ax.set_xlabel("timestep")
    ax.set_ylabel("episode reward")
    ax.legend(loc="best")
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- one run


def train_one(job: dict, cfg: dict, sweep_tags: dict, versions: dict, client: MlflowClient) -> dict:
    algo, seed, env_id = job["algo"], job["seed"], cfg["env"]["id"]
    algo_cls = getattr(stable_baselines3, algo)
    cid = common.config_id(algo, job["grid_values"])
    obs_names = cfg["env"].get("observation_names")

    with mlflow.start_run(run_name=run_name(job), nested=True) as run:
        run_id = run.info.run_id
        mlflow.set_tags({**sweep_tags, "algorithm": algo, "run_type": "sweep_child", "config_id": cid})
        hp = resolved_hparams(algo_cls, job["hparams"])
        mlflow.log_params(
            {
                "algorithm": algo,
                "env": env_id,
                "seed": seed,
                "total_timesteps": job["total_timesteps"],
                "n_envs": job["n_envs"],
                **{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in hp.items()},
                **{f"version.{k}": v for k, v in versions.items()},
            }
        )

        # ---- train
        set_random_seed(seed)
        torch.set_num_threads(int(cfg.get("torch_threads", 1)))
        env = make_vec_env(env_id, n_envs=job["n_envs"], seed=seed)
        model = algo_cls("MlpPolicy", env, seed=seed, verbose=0, device="cpu", **job["hparams"])
        buffer = MetricBuffer(run_id, client, flush_every=int(cfg["logging"]["flush_every"]))
        model.set_logger(mlflow_sb3_logger(buffer))
        callback = MlflowEpisodeCallback(buffer, rolling_window=int(cfg["logging"]["rolling_window"]))

        t0 = time.perf_counter()
        model.learn(total_timesteps=job["total_timesteps"], callback=callback, log_interval=job["log_interval"])
        train_time = time.perf_counter() - t0
        buffer.flush()
        env.close()

        # ---- evaluate (deterministic policy, same episodes for every run)
        ev = cfg["evaluation"]
        eval_env = make_vec_env(env_id, n_envs=int(ev.get("n_envs", 1)), seed=int(ev["seed"]))
        ep_rewards, ep_lengths = evaluate_policy(
            model, eval_env, n_eval_episodes=int(ev["n_episodes"]),
            deterministic=bool(ev["deterministic"]), return_episode_rewards=True,
        )
        eval_env.close()
        eval_mean, eval_std = float(np.mean(ep_rewards)), float(np.std(ep_rewards))
        mlflow.log_metrics(
            {
                "eval_mean_reward": eval_mean,
                "eval_std_reward": eval_std,
                "eval_min_reward": float(np.min(ep_rewards)),
                "eval_mean_length": float(np.mean(ep_lengths)),
                "train_time_s": train_time,
                "train_fps": job["total_timesteps"] / train_time,
                "train_episodes": len(callback.history),
                "final_rolling_mean_reward": callback.final_rolling_mean,
            }
        )

        # ---- artifacts
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            g = cfg["gif"]
            gif_reward, gif_len, observations = common.record_episode_gif(
                lambda o: model.predict(o, deterministic=True)[0], env_id, tmp / "agent.gif",
                seed=int(g["seed"]), max_steps=int(g["max_steps"]), frame_skip=int(g["frame_skip"]),
                downscale=int(g["downscale"]), fps=int(g["fps"]),
            )
            mlflow.log_metrics({"gif_episode_reward": gif_reward, "gif_episode_length": gif_len})
            mlflow.log_artifact(str(tmp / "agent.gif"))

            plot_learning_curve(
                callback.history,
                f"{run_name(job)}  (eval {eval_mean:.1f} ± {eval_std:.1f})",
                common.algo_color(algo), gym.spec(env_id).reward_threshold,
                callback.rolling_window, tmp / "learning_curve.png",
            )
            mlflow.log_artifact(str(tmp / "learning_curve.png"))

            model.save(tmp / "model.zip")
            mlflow.log_artifact(str(tmp / "model.zip"), artifact_path="sb3_model")

            # ---- pyfunc model: observations in, actions out
            columns = obs_names or [f"obs_{i}" for i in range(len(observations[0]))]
            example = pd.DataFrame(np.array(observations[:5], dtype=np.float64), columns=columns)
            actions = model.predict(example.to_numpy(np.float32), deterministic=True)[0].astype(np.int64)
            signature = infer_signature(example, actions, params={"deterministic": True})
            info = mlflow.pyfunc.log_model(
                name="policy",
                python_model=PYFUNC_CODE,
                artifacts={"sb3_model": str(tmp / "model.zip")},
                model_config={"algorithm": algo, "env_id": env_id, "observation_names": columns},
                signature=signature,
                input_example=example,
                pip_requirements=pinned_requirements(),
            )
            mlflow.set_tag("model_uri", info.model_uri)

        print(f"  {run_name(job):<32} eval {eval_mean:6.1f} +/- {eval_std:5.1f}   "
              f"train {train_time:5.1f}s   {buffer.n_logged} metric points")
        return {"run_id": run_id, "eval_mean_reward": eval_mean, "eval_std_reward": eval_std}


# --------------------------------------------------------------------------- registry


def select_best(exp_id: str, parent_id: str) -> pd.Series:
    """Best child by mean eval reward, tie-break lower std, then shorter training time."""
    runs = mlflow.search_runs(
        experiment_ids=[exp_id],
        filter_string=f"tags.mlflow.parentRunId = '{parent_id}' and attributes.status = 'FINISHED'",
        order_by=["metrics.eval_mean_reward DESC", "metrics.eval_std_reward ASC"],
    )
    if runs.empty:
        raise RuntimeError("No finished child runs to choose from.")
    runs = runs.sort_values(
        ["metrics.eval_mean_reward", "metrics.eval_std_reward", "metrics.train_time_s"],
        ascending=[False, True, True], kind="stable",
    )
    return runs.iloc[0]


def is_better(new_mean: float, new_std: float, old_mean: float, old_std: float) -> bool:
    return new_mean > old_mean or (new_mean == old_mean and new_std < old_std)


def update_registry(cfg: dict, exp_id: str, parent_id: str, client: MlflowClient) -> dict:
    reg = cfg["registry"]
    name, champ_alias, chall_alias = reg["model_name"], reg["champion_alias"], reg["challenger_alias"]
    best = select_best(exp_id, parent_id)
    new_mean, new_std = float(best["metrics.eval_mean_reward"]), float(best["metrics.eval_std_reward"])

    previous = None
    try:
        previous = client.get_model_version_by_alias(name, champ_alias)
    except MlflowException:
        pass

    if previous is not None:
        try:
            prev_metrics = client.get_run(previous.run_id).data.metrics
            old_mean, old_std = prev_metrics["eval_mean_reward"], prev_metrics["eval_std_reward"]
        except (MlflowException, KeyError):
            old_mean = float(previous.tags.get("eval_mean_reward", "-inf"))
            old_std = float(previous.tags.get("eval_std_reward", "inf"))
        promote = is_better(new_mean, new_std, old_mean, old_std)
    else:
        old_mean = old_std = None
        promote = True

    mv = mlflow.register_model(
        best["tags.model_uri"], name,
        tags={
            "algorithm": best["params.algorithm"], "env": best["params.env"], "seed": best["params.seed"],
            "config_id": best["tags.config_id"], "sweep": cfg["sweep_name"], "source_run_id": best.run_id,
            "eval_mean_reward": f"{new_mean}", "eval_std_reward": f"{new_std}",
        },
    )
    client.update_registered_model(
        name, description=f"Best {cfg['env']['id']} policy from the RL_Mlflow sweeps "
                          f"(pyfunc: observation DataFrame in, actions out). @{champ_alias} = current best.",
    )
    client.set_registered_model_tag(name, "env", cfg["env"]["id"])
    client.update_model_version(
        name, mv.version,
        description=f"{best['tags.mlflow.runName']}: eval reward {new_mean:.1f} +/- {new_std:.1f} "
                    f"over {cfg['evaluation']['n_episodes']} deterministic episodes.",
    )

    if promote:
        client.set_registered_model_alias(name, champ_alias, mv.version)
        reason = ("no previous champion" if previous is None else
                  f"{new_mean:.1f} +/- {new_std:.1f} beats v{previous.version} ({old_mean:.1f} +/- {old_std:.1f})")
        decision = "promoted"
    else:
        client.set_registered_model_alias(name, chall_alias, mv.version)
        reason = (f"{new_mean:.1f} +/- {new_std:.1f} does not beat champion v{previous.version} "
                  f"({old_mean:.1f} +/- {old_std:.1f}); champion alias left unchanged")
        decision = "kept_previous_champion"
    client.set_model_version_tag(name, mv.version, "promotion_decision", decision)

    champion = client.get_model_version_by_alias(name, champ_alias)
    record = {
        "decision": decision,
        "reason": reason,
        "registered_model": name,
        "new_version": mv.version,
        "new_run_id": best.run_id,
        "new_run_name": best["tags.mlflow.runName"],
        "new_eval_mean_reward": new_mean,
        "new_eval_std_reward": new_std,
        "previous_champion_version": previous.version if previous else None,
        "previous_eval_mean_reward": old_mean,
        "previous_eval_std_reward": old_std,
        "champion_version_now": champion.version,
    }
    mlflow.log_dict(record, "registry/promotion_decision.json")
    mlflow.set_tags({"registry.decision": decision, "registry.champion_version": champion.version,
                     "registry.new_version": mv.version})
    return record


# --------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(common.DEFAULT_CONFIG))
    ap.add_argument("--total-timesteps", type=int, default=None, help="override timesteps for every algorithm")
    ap.add_argument("--algos", nargs="*", default=None, help="subset of algorithms to run, e.g. PPO")
    ap.add_argument("--no-register", action="store_true", help="skip the Model Registry step")
    args = ap.parse_args()

    cfg = common.load_config(args.config)
    exp_id = common.setup_mlflow(cfg)
    client = MlflowClient()
    common.apply_plot_style()
    jobs = expand_sweep(cfg, args.algos, args.total_timesteps)
    versions = common.library_versions()
    commit = common.git_commit()
    sweep_tags = {"env": cfg["env"]["id"], "sweep": cfg["sweep_name"]}
    if commit:
        sweep_tags["git_commit"] = commit

    print(f"Tracking URI : {mlflow.get_tracking_uri()}")
    print(f"Experiment   : {cfg['experiment_name']} (id {exp_id})")
    print(f"Sweep        : {len(jobs)} runs ({', '.join(sorted({j['algo'] for j in jobs}))}, seeds {cfg['seeds']})")

    t_sweep = time.perf_counter()
    with mlflow.start_run(run_name=f"{cfg['sweep_name']}-{time.strftime('%Y%m%d-%H%M%S')}") as parent:
        mlflow.set_tags({**sweep_tags, "run_type": "sweep_parent",
                         "mlflow.note.content": "RL hyperparameter sweep; one nested child run per config and seed."})
        mlflow.log_params(
            {
                "env": cfg["env"]["id"],
                "algorithms": ",".join(sorted({j["algo"] for j in jobs})),
                "seeds": ",".join(map(str, cfg["seeds"])),
                "n_runs": len(jobs),
                "eval_episodes": cfg["evaluation"]["n_episodes"],
                **{f"total_timesteps.{a}": next(j["total_timesteps"] for j in jobs if j["algo"] == a)
                   for a in sorted({j["algo"] for j in jobs})},
                **{f"version.{k}": v for k, v in versions.items()},
            }
        )
        mlflow.log_artifact(cfg["_path"], artifact_path="config")

        results, failed = [], 0
        for i, job in enumerate(jobs, 1):
            print(f"[{i:>2}/{len(jobs)}]", end="")
            try:
                results.append(train_one(job, cfg, sweep_tags, versions, client))
            except Exception as exc:  # keep the sweep going; the child run is marked FAILED
                failed += 1
                print(f"  {run_name(job)} FAILED: {exc!r}")

        sweep_time = time.perf_counter() - t_sweep
        mlflow.log_metrics({"sweep_wall_time_s": sweep_time, "n_child_runs": len(results), "n_failed_runs": failed})
        if results:
            mlflow.log_metric("best_eval_mean_reward", max(r["eval_mean_reward"] for r in results))
        print(f"\nSweep finished in {sweep_time / 60:.1f} min ({failed} failed). Parent run: {parent.info.run_id}")

        if results and not args.no_register:
            record = update_registry(cfg, exp_id, parent.info.run_id, client)
            print(f"\nRegistry '{record['registered_model']}': {record['decision']}")
            print(f"  best run   : {record['new_run_name']} -> version {record['new_version']}")
            print(f"  reason     : {record['reason']}")
            print(f"  @{cfg['registry']['champion_alias']} -> version {record['champion_version_now']}")


if __name__ == "__main__":
    main()
