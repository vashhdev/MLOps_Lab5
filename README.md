# MLOps_Lab5: MLflow experiment tracking with an RL twist

My take on the [MLflow labs](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Experiment_Tracking_Labs/Mlflow_Labs)
from the MLOps course. The original labs track scikit-learn / XGBoost models on tabular data
(diabetes, wine quality). This version tracks **reinforcement learning agents** instead:
PPO and DQN agents from [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) learn to
balance a pole in Gymnasium's `CartPole-v1`, a hyperparameter sweep is logged as nested MLflow
runs, every run gets learning curves and a GIF of the trained agent playing, and the best policy
is registered in the MLflow Model Registry under the alias `@champion`.

<p align="center">
  <img src="results/champion_replay.gif" width="360" alt="The registered champion PPO policy balancing the pole for the full 500 steps">
  <br><em>The <code>@champion</code> policy, loaded from the registry by <code>evaluate.py</code>, balancing for the full 500 steps.</em>
</p>

![Eval reward per config, averaged over seeds](results/eval_reward_by_config.png)

## Contents

- [Concept](#concept)
- [Project layout](#project-layout)
- [Setup](#setup)
- [Running it](#running-it)
- [Exploring the MLflow UI](#exploring-the-mlflow-ui)
- [Results](#results)
- [Model Registry and promotion logic](#model-registry-and-promotion-logic)
- [Serving the champion over REST](#serving-the-champion-over-rest)
- [Optional: LunarLander-v3](#optional-lunarlander-v3)
- [MLflow concepts: original lab vs this version](#mlflow-concepts-original-lab-vs-this-version)
- [Changes from the original lab](#changes-from-the-original-lab)
- [Notes and troubleshooting](#notes-and-troubleshooting)

## Concept

In supervised learning a run ends with one score (RMSE, AUC). In RL the interesting part is the
**learning curve**: reward per episode as training goes on, which is noisy, seed dependent, and
can collapse after it peaks. So the tracking here is built around that:

1. **Sweep.** `train.py` expands the grid in `config.yaml`: 2 algorithms x 2 learning rates x
   2 discount factors x 2 seeds = **16 runs**. The sweep is one parent run; each
   (config, seed) is a nested child run.
2. **Step-wise logging.** A custom SB3 callback logs `episode_reward`, `episode_length` and
   `rolling_mean_reward_20` with `step = timestep` after every episode, so the MLflow UI draws
   them as learning curves. SB3's own internal stats (`train/loss`, `rollout/exploration_rate`,
   `time/fps`, ...) are piped into MLflow too.
3. **Final evaluation.** After training, the deterministic policy plays the same 20 evaluation
   episodes for every run (fixed eval seed), giving `eval_mean_reward` and `eval_std_reward`,
   plus `train_time_s`.
4. **Artifacts.** Per run: `agent.gif` (the trained agent playing one episode),
   `learning_curve.png`, `sb3_model/model.zip`, and a **custom pyfunc model** (`policy`) that
   maps an observation DataFrame to actions.
5. **Registry.** The best child run (highest mean eval reward, tie-break lower std) is registered
   as `cartpole-policy`. The `@champion` alias only moves if the new version beats the current
   champion; the decision is logged.
6. **Reproduce.** `evaluate.py` loads `models:/cartpole-policy@champion` with
   `mlflow.pyfunc.load_model`, replays it and saves a fresh GIF, using nothing but the registry.
7. **Compare.** `compare.py` pulls all child runs with `mlflow.search_runs`, aggregates over
   seeds, and plots configs and learning curves (fetched with `MlflowClient.get_metric_history`).

Everything runs locally on CPU: SQLite tracking backend (`mlflow.db`, required for the Model
Registry) and a local artifact store (`mlruns/`).

## Project layout

```
MLOps_Lab5/
  config.yaml              env, algorithms, hyperparameter grid, timesteps, seeds, registry names
  config_lunarlander.yaml  optional second environment (same scripts, own experiment + model)
  train.py                 runs the sweep (parent + nested child runs), then updates the registry
  callbacks.py             custom SB3 callback + SB3 logger output that log to MLflow
  pyfunc_policy.py         mlflow.pyfunc.PythonModel wrapper around an SB3 policy (models from code)
  evaluate.py              loads models:/cartpole-policy@champion and replays it
  compare.py               queries MLflow, writes comparison tables and plots
  serve_client.py          plays CartPole through `mlflow models serve` (REST /invocations)
  common.py                shared helpers: config, tracking setup, GIF recording, plot style
  requirements.txt         pinned dependencies
  results/                 tables, plots and the champion GIF written by compare.py / evaluate.py
  results/lunarlander/     the same for the optional LunarLander sweep
  mlflow.db, mlruns/       created on first run (git-ignored)
```

## Setup

Python 3.11, CPU only. Clone the repo and run everything from its root:

```powershell
# Windows PowerShell
git clone https://github.com/vashhdev/MLOps_Lab5.git
cd MLOps_Lab5
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# macOS / Linux / Git Bash
git clone https://github.com/vashhdev/MLOps_Lab5.git
cd MLOps_Lab5
python -m venv .venv
source .venv/bin/activate        # Git Bash on Windows: source .venv/Scripts/activate
pip install -r requirements.txt
```

`gymnasium[classic-control]` pulls in `pygame-ce`, which CartPole needs for
`render_mode="rgb_array"` (the GIFs). Training itself needs no extra dependencies.

## Running it

All commands run from the repo root with the venv active.

```bash
python train.py      # full sweep: 16 runs (7.2 min on CPU here), then registry update
python compare.py    # tables + plots into results/, also logged to the sweep's parent run
python evaluate.py   # load models:/cartpole-policy@champion, 10 episodes, fresh GIF
```

Useful options:

```bash
python train.py --total-timesteps 5000     # quick smoke test (every algorithm)
python train.py --algos PPO                # only one algorithm
python train.py --no-register              # skip the registry step
python compare.py --parent-run-id <id>     # compare an older sweep (default: latest)
python evaluate.py --model-uri models:/cartpole-policy/1     # a specific version
python evaluate.py --model-uri runs:/<run_id>/policy         # any logged run
```

**Time budget.** Timesteps are set per algorithm in `config.yaml` (`total_timesteps`, 50k for
both). PPO with 8 parallel envs trains at ~6k steps/s (~8 s per run); DQN with the RL Zoo
CartPole settings does ~1.1k steps/s (~45 s per run), so DQN dominates the sweep time. Halve
`total_timesteps` or drop a seed if your machine is slower; `--total-timesteps` overrides all
algorithms at once.

## Exploring the MLflow UI

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Run it from the repo root and open <http://127.0.0.1:5000>. What to look at:

- **Experiment `rl-cartpole-sweep`**: each sweep is one parent run (`cartpole-grid-v1-<timestamp>`);
  expand it to see the 16 nested child runs (`PPO-g0.98-lr0.001-s0`, ...). Add the columns
  `eval_mean_reward`, `eval_std_reward`, `train_time_s` and sort.
- **Learning curves**: open a child run, *Model metrics* tab: `episode_reward`,
  `rolling_mean_reward_20` and `episode_length` are plotted against the timestep. Select several
  runs and use the *Chart* view of the experiment to overlay them (group by `algorithm` tag).
  The `train/*`, `rollout/*` and `time/*` charts come from SB3's internal logger.
- **Compare runs**: select child runs, *Compare*: parallel coordinates of `learning_rate`,
  `gamma` and `eval_mean_reward`, or a scatter of `learning_rate` vs `eval_mean_reward`.
- **Artifacts** of a child run: `agent.gif` previews inline (the agent playing),
  `learning_curve.png`, and `sb3_model/model.zip`. The pyfunc model shows up under the run's
  *Logged models* (MLflow 3 stores it as a LoggedModel with its signature, input example and
  pinned requirements).
- **Parent run**: `config/config.yaml` (the exact config of the sweep),
  `registry/promotion_decision.json` (why the champion did or did not move), the
  `registry.*` tags, and `comparison/` (tables + plots from `compare.py`).
- **Models** page, `cartpole-policy`: one version per sweep winner, each with tags
  (`config_id`, `eval_mean_reward`, `source_run_id`, `promotion_decision`) and the
  **`@champion`** alias on the current best. A sweep winner that lost against the champion
  gets **`@challenger`**.

## Results

Full sweep from `config.yaml`: 16 runs (2 algorithms x 4 configs x 2 seeds, 50k timesteps
each), **7.2 minutes** wall clock on CPU, 0 failed runs. Configs averaged over both seeds
(`results/configs_by_eval_reward.md`, written by `compare.py`), sorted by mean eval reward:

| algorithm | gamma | learning_rate | n_seeds | mean_eval_reward | std_eval_reward | worst_seed | best_seed | mean_train_time_s |
|---|---|---|---|---|---|---|---|---|
| PPO | 0.99 | 0.001 | 2 | 500.0 | 0.0 | 500.0 | 500.0 | 7.6 |
| PPO | 0.98 | 0.001 | 2 | 500.0 | 0.0 | 500.0 | 500.0 | 7.6 |
| DQN | 0.99 | 0.0023 | 2 | 500.0 | 0.0 | 500.0 | 500.0 | 45.0 |
| DQN | 0.98 | 0.0023 | 2 | 483.1 | 60.8 | 466.2 | 500.0 | 45.2 |
| DQN | 0.98 | 0.001 | 2 | 437.8 | 80.8 | 375.6 | 500.0 | 40.8 |
| PPO | 0.98 | 0.0003 | 2 | 360.7 | 139.6 | 221.3 | 500.0 | 8.2 |
| DQN | 0.99 | 0.001 | 2 | 355.8 | 144.2 | 211.7 | 500.0 | 42.4 |
| PPO | 0.99 | 0.0003 | 2 | 301.6 | 43.6 | 270.4 | 332.9 | 7.5 |

`std_eval_reward` is the std over all 40 evaluation episodes of a config (20 per seed), i.e.
within-seed plus between-seed spread. Per-run numbers are in `results/runs.csv`.

![Learning curves, PPO vs DQN](results/learning_curves_ppo_vs_dqn.png)

What the sweep shows:

- **Learning rate matters most for PPO at this budget.** Both `lr=0.001` PPO configs are perfect
  on both seeds; with `lr=0.0003` PPO has not converged after 50k steps (300-360).
- **Seeds matter.** `PPO gamma=0.98 lr=0.0003` scored 221 on seed 0 and 500 on seed 1;
  `DQN gamma=0.99 lr=0.001` scored 212 and 500. A single-seed sweep would have ranked these
  configs very differently, which is why every config runs twice.
- **PPO is ~6x cheaper here.** Same 50k timesteps, ~8 s per PPO run vs ~45 s per DQN run
  (DQN does 128 gradient steps every 256 env steps on a 256x256 network).
- **Training curves sit below eval scores.** The learning curves use the *training* episodes
  (PPO samples from its stochastic policy, DQN explores with epsilon-greedy) and average over
  all configs, good and bad, while the eval uses the deterministic policy. Individual PPO runs
  also show the classic RL collapse-and-recover pattern around 30k-45k steps.

**Champion.** Three configs tie at 500 +/- 0, and 10 of the 16 individual runs do. Among those
the tie-break (shortest training time, 7.5 s) picked the run `PPO-g0.99-lr0.001-s0`, registered as `cartpole-policy` **version 1**
with alias **`@champion`** (decision `promoted`, reason "no previous champion"). Running
`evaluate.py` against `models:/cartpole-policy@champion` reproduced it from the registry:
**500.0 +/- 0.0 over 10 episodes**, plus one batched `predict` over all 5,000 visited
observations.

**Where the GIFs are.**

- `results/champion_replay.gif`: fresh replay of the champion, recorded by `evaluate.py`.
- `mlruns/<run_id>/artifacts/agent.gif`: one per training run (16 for CartPole), viewable in the
  UI under each run's *Artifacts* tab. The champion's own training-time GIF is in its source run
  (`source_run_id` tag on the model version).

## Model Registry and promotion logic

At the end of `train.py`:

1. `mlflow.search_runs` fetches the finished child runs of this sweep, ordered by
   `metrics.eval_mean_reward DESC, metrics.eval_std_reward ASC`. Ties on both (several configs
   reach the maximum of 500 +/- 0) are broken by shorter `train_time_s`, so the choice is
   deterministic.
2. The winner's pyfunc model is registered as a new version of `cartpole-policy`, with tags and a
   description.
3. If `@champion` does not exist yet, it is set on the new version. If it exists, the new version
   only takes it when it is **strictly better**: higher mean eval reward, or equal mean and lower
   std. Otherwise the champion stays and the new version gets `@challenger`.
4. The decision (`promoted` / `kept_previous_champion`), the reason and both scores are written
   to `registry/promotion_decision.json` on the parent run, to the parent's `registry.*` tags,
   and to the version's `promotion_decision` tag.

Aliases replace the deprecated stages (`transition_model_version_stage(..., "Production")`) used
in the original lab; consumers load `models:/cartpole-policy@champion` and get whatever version
the alias points to.

## Serving the champion over REST

The original lab serves the model with `mlflow models serve` and posts to `/invocations`. Same
here, in a second terminal (venv active, from the repo root):

```powershell
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"     # bash: export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
mlflow models serve -m "models:/cartpole-policy@champion" --env-manager local -h 127.0.0.1 -p 5001
```

Then `python serve_client.py` sends one batched request and plays 3 episodes where every action
comes from the HTTP endpoint (against the current champion: 500, 500, 500). Request format:

```json
{"dataframe_split": {"columns": ["cart_position", "cart_velocity", "pole_angle", "pole_angular_velocity"],
                     "data": [[0.01, -0.02, 0.03, 0.04]]},
 "params": {"deterministic": true}}
```

## Optional: LunarLander-v3

`gymnasium[box2d]` installed cleanly on Windows / Python 3.11 here (Box2D 2.3.10 ships a
prebuilt wheel, no swig or compiler needed), so the second environment is included:

```bash
pip install "gymnasium[box2d]==1.4.0"
python train.py    --config config_lunarlander.yaml
python compare.py  --config config_lunarlander.yaml   # writes results/lunarlander/
python evaluate.py --config config_lunarlander.yaml
```

Same scripts, separate experiment (`rl-lunarlander-sweep`), registered model
(`lunarlander-policy`) and results folder. Only the config changes: env id, 8 observation
column names, PPO with 16 envs, and a learning-rate grid (DQN is in the file but disabled,
it is ~10x slower here). LunarLander needs far more training than CartPole, so this sweep is
outside the 10-minute CartPole budget: 4 runs x 500k steps took **12.2 minutes**.

<p align="center">
  <img src="results/lunarlander/champion_replay.gif" width="360" alt="The LunarLander champion landing between the flags">
</p>

| learning_rate | n_seeds | mean_eval_reward | std_eval_reward | worst_seed | best_seed | mean_train_time_s |
|---|---|---|---|---|---|---|
| 0.001 | 2 | 217.1 | 71.1 | 189.6 | 244.5 | 169.7 |
| 0.0003 | 2 | 198.2 | 63.8 | 153.7 | 242.6 | 184.8 |

It also shows the promotion logic across two sweeps. A first sweep with 300k steps and
`batch_size=256` (`lunarlander-grid-v1`) never learned to land (best run -29.4 +/- 97.5); it
became version 1 and `@champion` because there was no champion yet. The second sweep
(`lunarlander-grid-v2`, the current config) registered version 2 at 244.5 +/- 21.7, which beats
version 1, so the alias moved: `promotion_decision.json` on that sweep's parent run records
`"decision": "promoted"` and the reason "244.5 +/- 21.7 beats v1 (-29.4 +/- 97.5)".
`evaluate.py` then replayed `models:/lunarlander-policy@champion` at 242.5 +/- 24.3 over 10
episodes. Plots: `results/lunarlander/`.

## MLflow concepts: original lab vs this version

| Concept in the original lab | Where it is here |
|---|---|
| `mlflow.set_experiment`, `mlflow.start_run` | `common.setup_mlflow` creates `rl-cartpole-sweep` with an explicit local artifact location; `train.py` opens the runs |
| `log_param` / `log_metric` | params: algorithm, env, every constructor hyperparameter (defaults included), seed, total_timesteps, library versions; metrics: eval and timing metrics |
| `mlflow.autolog()` | SB3 has no autolog integration, so `callbacks.py` is the hand-written equivalent (episode metrics + SB3's internal logger) |
| `infer_signature` + `log_model(..., signature=...)` | `infer_signature(observation DataFrame, actions, params={"deterministic": True})`, plus an `input_example` |
| `mlflow.pyfunc.PythonModel` wrapper (`SklearnModelWrapper`) | `SB3PolicyModel` in `pyfunc_policy.py`, logged with "models from code" (no pickled object) |
| `pip_requirements` / `extra_pip_requirements`, `download_artifacts` (serving.py) | explicit pinned `pip_requirements`; `evaluate.py` reads them back with `mlflow.pyfunc.get_model_dependencies` |
| "Model registry does not work with file store" | SQLite backend (`sqlite:///mlflow.db`) |
| `registered_model_name=` / `mlflow.register_model` | `mlflow.register_model` of the sweep winner |
| `transition_model_version_stage("Production")` | aliases `@champion` / `@challenger` with promotion logic |
| `mlflow.pyfunc.load_model("models:/wine_quality/production")` | `mlflow.pyfunc.load_model("models:/cartpole-policy@champion")` in `evaluate.py` |
| Load a model from a run path | `evaluate.py --model-uri runs:/<run_id>/policy` |
| `mlflow.search_runs(filter_string=..., order_by=...)` | champion selection in `train.py`, everything in `compare.py` |
| Nested runs for the Hyperopt sweep | grid sweep: parent run + `start_run(nested=True)` per config and seed |
| Batch inference (`spark_udf`) | `evaluate.py` scores every visited observation in one `predict` call (pandas instead of Spark) |
| `mlflow models serve` + `POST /invocations` | same command, `serve_client.py` drives the environment through it |
| `mlflow ui` | `mlflow ui --backend-store-uri sqlite:///mlflow.db` |

## Changes from the original lab

- **RL instead of sklearn.** PPO and DQN agents (Stable-Baselines3) on Gymnasium `CartPole-v1`
  instead of ElasticNet / RandomForest / XGBoost on tabular data. The "dataset" is generated by
  the agent interacting with the environment.
- **Custom step-wise logging callback.** No autolog exists for SB3, so `callbacks.py` logs every
  episode's reward and length plus a 20-episode rolling mean with `step=timestep`, which the UI
  turns into learning curves. It also forwards SB3's internal logger (`train/loss`, `time/fps`,
  ...). Metrics are buffered and written with `MlflowClient.log_batch` so logging thousands of
  points to SQLite does not slow training down.
- **Nested sweep runs.** One parent run per sweep with a nested child run per
  (algorithm, config, seed); the parent holds the config file, the comparison plots and the
  registry decision. The grid lives in `config.yaml` instead of being hard-coded.
- **Multiple seeds.** Every config is trained with 2 seeds and evaluated on the same fixed set of
  20 episodes, and `compare.py` reports the mean over seeds with a pooled std, because single RL
  runs are notoriously seed dependent.
- **GIF artifacts.** Each run logs a GIF of its trained agent (rendered with
  `render_mode="rgb_array"`, written with imageio), so you can *see* what a reward of 200 vs
  500 means directly in the MLflow UI.
- **Custom pyfunc model.** The SB3 policy is wrapped in a `mlflow.pyfunc.PythonModel` (models from
  code) with a signature, input example, model config and pinned requirements, so it can be
  loaded generically with `mlflow.pyfunc.load_model` and served with `mlflow models serve`
  without importing anything from this repo.
- **Registry with champion alias and promotion logic.** Aliases instead of the deprecated stages,
  and the alias only moves when the new sweep's winner is strictly better than the current
  champion; the decision is logged as a JSON artifact and tags.
- **Programmatic run comparison.** `compare.py` uses `mlflow.search_runs` and
  `MlflowClient.get_metric_history` to build the config table and comparison plots, and logs them
  back to the sweep's parent run.
- **Reproducibility from the registry alone.** `evaluate.py` needs only the registry: the model
  weights, wrapper code, environment id and observation schema all travel with the model version.
- Also new: run provenance tags (git commit, sweep name, library versions), REST serving client,
  and an optional second environment (LunarLander-v3) driven by the same scripts.

## Notes and troubleshooting

- **Where the files are.** Run artifacts live in `mlruns/<run_id>/artifacts/`; MLflow 3 stores
  logged pyfunc models separately in `mlruns/models/<model_id>/artifacts/`. Both are git-ignored,
  as is `mlflow.db`; delete all three to start from scratch.
- **`mlflow models serve` on Windows** starts `uvicorn` from `PATH`, so activate the venv first,
  otherwise a global Python's uvicorn (without MLflow) is picked up and the server exits.
- **Ties at 500.** CartPole-v1 caps episodes at 500 steps, so several configs reach a perfect
  500 +/- 0. That is why the tie-breaks exist and why re-running the sweep usually keeps the
  existing champion.
- **Rendering** needs `pygame-ce` (installed through `gymnasium[classic-control]`); headless Linux
  works as-is because `rgb_array` mode does not open a window.
