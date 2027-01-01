"""
Train one DQN agent on WaslaEnv with Stable-Baselines3.

    python train.py --history 4 --seed 0
    python train.py --history 1 --seed 2
    python train.py --history 4 --seed 0 --loophole        # reward check: no call / switch penalty

Outputs (in runs/<tag>/seed<seed>/): progress.csv (TD loss, epsilon), evals.csv (greedy
evaluation every EVAL_FREQ steps), model.zip (final), best_model.zip, run_info.json.
"""
import argparse
import json
import os
import platform
import time

import numpy as np
import pandas as pd
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from wasla import config
from wasla.env import WaslaEnv
from wasla.evaluation import run_episodes, sb3_policy


class GreedyEvalCallback(BaseCallback):
    """Every eval_freq steps, run the greedy policy (deterministic=True, epsilon = 0)
    on fixed validation days and log the metrics."""

    def __init__(self, env_kwargs, eval_freq, seeds, out_dir):
        super().__init__()
        self.env_kwargs, self.eval_freq, self.seeds, self.out_dir = env_kwargs, eval_freq, seeds, out_dir
        self.rows, self.best = [], -np.inf

    def _evaluate(self):
        res = run_episodes(WaslaEnv(**self.env_kwargs), sb3_policy(self.model), self.seeds)
        row = {"timesteps": self.num_timesteps, **res["summary"]}
        self.rows.append(row)
        if row["return_mean"] > self.best:
            self.best = row["return_mean"]
            self.model.save(os.path.join(self.out_dir, "best_model"))
        pd.DataFrame(self.rows).to_csv(os.path.join(self.out_dir, "evals.csv"), index=False)

    def _on_training_start(self):
        self._evaluate()

    def _on_step(self):
        if self.num_timesteps % self.eval_freq == 0:
            self._evaluate()
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--history", type=int, default=config.MAIN_HISTORY)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=config.TOTAL_STEPS)
    p.add_argument("--loophole", action="store_true", help="no penalty for dropped calls or switches")
    p.add_argument("--runs-dir", type=str, default="runs")
    args = p.parse_args()

    tag = "loophole" if args.loophole else f"history{args.history}"
    out_dir = os.path.join(args.runs_dir, tag, f"seed{args.seed}")
    os.makedirs(out_dir, exist_ok=True)
    env_kwargs = {"history": args.history}
    if args.loophole:
        env_kwargs.update(config.LOOPHOLE_KWARGS)

    try:  # a small MLP trains faster on one CPU thread, and parallel runs do not fight
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass

    env = Monitor(WaslaEnv(**env_kwargs), os.path.join(out_dir, "monitor"))
    model = DQN("MlpPolicy", env, seed=args.seed, device="cpu", verbose=0, **config.DQN_PARAMS)
    model.set_logger(configure(out_dir, ["csv"]))
    cb = GreedyEvalCallback(env_kwargs, config.EVAL_FREQ, config.VALIDATION_SEEDS, out_dir)
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=cb, log_interval=5, progress_bar=False)
    wall = time.time() - t0
    model.save(os.path.join(out_dir, "model"))

    try:
        import torch
        torch_info = {"torch": torch.__version__}
    except Exception:
        torch_info = {}
    info = {"tag": tag, "seed": args.seed, "env_kwargs": env_kwargs, "total_timesteps": args.steps,
            "wall_clock_seconds": wall,
            "hardware": {"platform": platform.platform(), "processor": platform.processor(),
                         "cpu_count": os.cpu_count(), "device": "cpu", **torch_info}}
    with open(os.path.join(out_dir, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"[done] {tag} seed {args.seed}: {wall / 60:.1f} min, best validation return {cb.best:.2f}", flush=True)


if __name__ == "__main__":
    main()
