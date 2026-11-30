"""Compare sweep runs programmatically: query MLflow, build tables and plots.

    python compare.py                      # latest sweep
    python compare.py --parent-run-id <id> # a specific sweep

Outputs (in results/, and logged to the sweep's parent run under comparison/):
    runs.csv                       every child run, one row each
    configs_by_eval_reward.csv/.md configs averaged over seeds, best first
    eval_reward_by_config.png      mean +/- std eval reward per config
    learning_curves_ppo_vs_dqn.png rolling-mean learning curves, PPO vs DQN (named after the algorithms run)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import common  # sets MLFLOW_DISABLE_AGENT_HINT before mlflow is imported

import gymnasium as gym
import mlflow
from mlflow import MlflowClient


def fetch_children(exp_id: str, parent_id: str, grid_keys: list[str]) -> pd.DataFrame:
    runs = mlflow.search_runs(
        experiment_ids=[exp_id],
        filter_string=f"tags.mlflow.parentRunId = '{parent_id}' and attributes.status = 'FINISHED'",
        order_by=["metrics.eval_mean_reward DESC", "metrics.eval_std_reward ASC"],
    )
    if runs.empty:
        raise SystemExit(f"No finished child runs under parent {parent_id}.")
    cols = {
        "run_id": "run_id",
        "tags.mlflow.runName": "run_name",
        "tags.config_id": "config_id",
        "params.algorithm": "algorithm",
        "params.seed": "seed",
        **{f"params.{k}": k for k in grid_keys},
        "params.total_timesteps": "total_timesteps",
        "metrics.eval_mean_reward": "eval_mean_reward",
        "metrics.eval_std_reward": "eval_std_reward",
        "metrics.final_rolling_mean_reward": "final_rolling_mean_reward",
        "metrics.train_time_s": "train_time_s",
    }
    df = runs[[c for c in cols if c in runs.columns]].rename(columns=cols)
    for k in grid_keys:
        df[k] = pd.to_numeric(df[k], errors="coerce")
    return df


def aggregate(df: pd.DataFrame, grid_keys: list[str]) -> pd.DataFrame:
    def summarize(g: pd.DataFrame) -> pd.Series:
        means, stds = g["eval_mean_reward"].to_numpy(), g["eval_std_reward"].to_numpy()
        # std over all eval episodes of all seeds = within-seed variance + between-seed variance
        pooled = float(np.sqrt(np.mean(stds**2) + np.mean((means - means.mean()) ** 2)))
        row = {"algorithm": g["algorithm"].iloc[0]}
        row.update({k: g[k].iloc[0] for k in grid_keys})
        row.update(
            {
                "n_seeds": len(g),
                "mean_eval_reward": means.mean(),
                "std_eval_reward": pooled,
                "worst_seed": means.min(),
                "best_seed": means.max(),
                "mean_train_time_s": g["train_time_s"].mean(),
            }
        )
        return pd.Series(row)

    agg = df.groupby("config_id", sort=False).apply(summarize, include_groups=False).reset_index()
    # same ordering rule as the registry: mean desc, std asc, then faster training
    return agg.sort_values(["mean_eval_reward", "std_eval_reward", "mean_train_time_s"],
                           ascending=[False, True, True], kind="stable").reset_index(drop=True)


def to_markdown(df: pd.DataFrame) -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.1f}" if abs(v) >= 1 or v == 0 else f"{v:g}"
        return str(v)

    lines = ["| " + " | ".join(df.columns) + " |", "|" + "|".join("---" for _ in df.columns) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def config_label(row, grid_keys: list[str]) -> str:
    short = {"learning_rate": "lr", "gamma": "γ"}
    parts = [f"{short.get(k, k)}={row[k]:g}" for k in grid_keys if pd.notna(row[k])]
    return f"{row['algorithm']}  " + "  ".join(parts)


def plot_config_rewards(agg: pd.DataFrame, runs: pd.DataFrame, grid_keys, threshold, path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    n = len(agg)
    fig, ax = plt.subplots(figsize=(8, 0.55 * n + 1.6))
    y = np.arange(n)[::-1]  # best config on top
    for yi, (_, row) in zip(y, agg.iterrows()):
        color = common.algo_color(row["algorithm"])
        lo = row["mean_eval_reward"] - row["std_eval_reward"]
        hi = row["mean_eval_reward"] + row["std_eval_reward"]
        ax.plot([lo, hi], [yi, yi], color=color, linewidth=2, solid_capstyle="round", zorder=2)
        seeds = runs.loc[runs["config_id"] == row["config_id"], "eval_mean_reward"]
        ax.scatter(seeds, [yi] * len(seeds), s=36, facecolors="white", edgecolors=color, linewidths=1.5, zorder=3)
        ax.scatter([row["mean_eval_reward"]], [yi], s=70, color=color, edgecolors="white", linewidths=2, zorder=4)
        ax.annotate(f"{row['mean_eval_reward']:.1f} ± {row['std_eval_reward']:.1f}", xy=(hi, yi),
                    xytext=(8, 0), textcoords="offset points", va="center", color=common.INK, fontsize=9)
    if threshold is not None:
        ax.axvline(threshold, color=common.INK_2, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.annotate(f"solved ({threshold:g})", xy=(threshold, y.max() + 0.5), xytext=(-4, 0),
                    textcoords="offset points", ha="right", va="bottom", color=common.INK_2, fontsize=9)
    ax.set_yticks(y, [config_label(r, grid_keys) for _, r in agg.iterrows()], color=common.INK)
    ax.set_ylim(-0.7, n - 0.1)
    # rewards can be negative (e.g. LunarLander); leave room on the right for the value labels
    x_lo = min(0.0, (agg["mean_eval_reward"] - agg["std_eval_reward"]).min(), runs["eval_mean_reward"].min())
    x_hi = max((agg["mean_eval_reward"] + agg["std_eval_reward"]).max(), runs["eval_mean_reward"].max(),
               threshold or 0)
    span = x_hi - x_lo
    ax.set_xlim(x_lo - 0.02 * span if x_lo < 0 else 0, x_hi + 0.2 * span)
    if x_lo < 0:
        ax.axvline(0, color=common.AXIS, linewidth=1, zorder=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("evaluation reward (deterministic policy)")
    ax.set_title("Eval reward per config, averaged over seeds", pad=22)
    ax.text(0, 1.02, "filled dot = mean over seeds · bar = ± std over all eval episodes · hollow = each seed",
            transform=ax.transAxes, color=common.INK_2, fontsize=9)
    algos = list(dict.fromkeys(agg["algorithm"]))
    handles = [Line2D([], [], color=common.algo_color(a), marker="o", linewidth=2, label=a) for a in algos]
    ax.legend(handles=handles, loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def plot_learning_curves(client: MlflowClient, runs: pd.DataFrame, key: str, threshold, path: Path) -> None:
    import matplotlib.pyplot as plt

    order = {a: i for i, a in enumerate(common.ALGO_COLORS)}  # PPO first, then DQN

    fig, ax = plt.subplots(figsize=(8, 4.4))
    end_labels = []  # (x, y, algo) of each mean curve's last point
    for algo, group in runs.sort_values("algorithm", key=lambda c: c.map(order)).groupby("algorithm", sort=False):
        color = common.algo_color(algo)
        curves = []
        for run_id in group["run_id"]:
            hist = sorted(client.get_metric_history(run_id, key), key=lambda m: m.step)
            if not hist:
                continue
            steps = np.array([m.step for m in hist])
            values = np.array([m.value for m in hist])
            curves.append((steps, values))
            ax.plot(steps, values, color=color, linewidth=1, alpha=0.22)
        if not curves:
            continue
        # mean curve on a shared grid, only where every run of this algorithm has data
        start = max(c[0][0] for c in curves)
        end = min(c[0][-1] for c in curves)
        grid = np.linspace(start, end, 200)
        mean = np.mean([np.interp(grid, s, v) for s, v in curves], axis=0)
        ax.plot(grid, mean, color=color, linewidth=2.2, label=f"{algo} (mean of {len(curves)} runs)")
        end_labels.append([grid[-1], mean[-1], algo])
    if threshold is not None:
        ax.axhline(threshold, color=common.INK_2, linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate(f"solved ({threshold:g})", xy=(0, threshold), xycoords=ax.get_yaxis_transform(),
                    xytext=(4, -4), textcoords="offset points", va="top", color=common.INK_2, fontsize=9)
    # direct labels at the line ends, nudged apart so they never overlap
    lo, hi = ax.get_ylim()
    min_gap = 0.06 * (hi - lo)
    end_labels.sort(key=lambda e: e[1])
    for prev, cur in zip(end_labels, end_labels[1:]):
        cur[1] = max(cur[1], prev[1] + min_gap)
    for x, y_text, algo in end_labels:
        ax.annotate(algo, xy=(x, y_text), xytext=(6, 0), textcoords="offset points", va="center",
                    color=common.INK, fontsize=10, fontweight="semibold", annotation_clip=False)
    ax.set_xlabel("timestep")
    ax.set_ylabel(f"rolling mean reward ({key.rsplit('_', 1)[-1]} episodes)")
    ax.set_title("Learning curves: " + " vs ".join(sorted(runs["algorithm"].unique(), key=lambda a: order.get(a, 99))), pad=22)
    ax.text(0, 1.02, "thin = individual runs (all configs and seeds) · thick = mean per algorithm",
            transform=ax.transAxes, color=common.INK_2, fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(common.DEFAULT_CONFIG))
    ap.add_argument("--parent-run-id", default=None, help="sweep parent run (default: latest)")
    ap.add_argument("--out", default=None, help="output folder (default: results_dir from the config)")
    args = ap.parse_args()

    cfg = common.load_config(args.config)
    exp_id = common.setup_mlflow(cfg, create=False)
    client = MlflowClient()
    common.apply_plot_style()

    parent = client.get_run(args.parent_run_id) if args.parent_run_id else common.latest_sweep_parent(client, exp_id)
    parent_id = parent.info.run_id
    grid_keys = sorted({k for spec in cfg["algorithms"].values() for k in spec.get("grid", {})})
    rolling_key = f"rolling_mean_reward_{cfg['logging']['rolling_window']}"
    threshold = gym.spec(cfg["env"]["id"]).reward_threshold

    runs = fetch_children(exp_id, parent_id, grid_keys)
    agg = aggregate(runs, grid_keys)

    out = Path(args.out) if args.out else common.results_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "runs.csv", index=False)
    agg.to_csv(out / "configs_by_eval_reward.csv", index=False)
    (out / "configs_by_eval_reward.md").write_text(to_markdown(agg.drop(columns=["config_id"])), encoding="utf-8")
    plot_config_rewards(agg, runs, grid_keys, threshold, out / "eval_reward_by_config.png")
    algos = [a for a in cfg["algorithms"] if a in set(runs["algorithm"])]
    curves_png = "learning_curves_" + "_vs_".join(a.lower() for a in algos) + ".png"
    plot_learning_curves(client, runs, rolling_key, threshold, out / curves_png)

    for name in ["runs.csv", "configs_by_eval_reward.csv", "configs_by_eval_reward.md",
                 "eval_reward_by_config.png", curves_png]:
        client.log_artifact(parent_id, str(out / name), artifact_path="comparison")

    print(f"Sweep parent run: {parent.info.run_name} ({parent_id}), {len(runs)} child runs\n")
    shown = agg.drop(columns=["config_id"]).copy()
    for k in grid_keys:
        shown[k] = shown[k].map(lambda v: "" if pd.isna(v) else f"{v:g}")
    with pd.option_context("display.width", 160, "display.max_columns", 20, "display.float_format", "{:.1f}".format):
        print(shown.to_string(index=False))
    print(f"\nSaved tables and plots to {out} and logged them to the parent run under comparison/")


if __name__ == "__main__":
    main()
