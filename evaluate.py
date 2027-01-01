"""
Final evaluation on 30 test days never used in training or validation.

    python evaluate.py

Writes results/test_episodes.csv, results/per_seed.csv and results/final_table.csv.
"""
import argparse
import glob
import json
import os

import pandas as pd
from stable_baselines3 import DQN

from wasla import config
from wasla.baselines import RandomPolicy, RulePolicy
from wasla.env import WaslaEnv
from wasla.evaluation import METRICS, baseline_policy, run_episodes, sb3_policy


def label_for(tag):
    if tag.startswith("history"):
        return f"DQN (history {tag[len('history'):]})"
    if tag == "loophole":
        return "DQN, no call/switch penalty (reward check)"
    return f"DQN ({tag})"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for run_dir in sorted(glob.glob(os.path.join(a.runs_dir, "*", "seed*"))):
        if not os.path.exists(os.path.join(run_dir, "model.zip")):
            continue
        info = json.load(open(os.path.join(run_dir, "run_info.json")))
        # every policy is scored with the normal reward, so the loophole run is comparable
        env_kwargs = {"history": info["env_kwargs"]["history"]}
        for ckpt in ["model", "best_model"]:
            path = os.path.join(run_dir, ckpt + ".zip")
            if not os.path.exists(path):
                continue
            model = DQN.load(path, device="cpu")
            res = run_episodes(WaslaEnv(**env_kwargs), sb3_policy(model), config.TEST_SEEDS)
            for ep in res["episodes"]:
                rows.append({"method": label_for(info["tag"]), "tag": info["tag"],
                             "checkpoint": "final" if ckpt == "model" else "best", "run_seed": info["seed"], **ep})
            print(f"{info['tag']} seed {info['seed']} {ckpt}: return {res['summary']['return_mean']:.2f}", flush=True)

    base_env = {"history": config.MAIN_HISTORY}
    for s in config.TRAIN_SEEDS:
        res = run_episodes(WaslaEnv(**base_env), baseline_policy(RandomPolicy(seed=s)), config.TEST_SEEDS)
        rows += [{"method": "Random policy", "tag": "random", "checkpoint": "-", "run_seed": s, **ep}
                 for ep in res["episodes"]]
    res = run_episodes(WaslaEnv(**base_env), baseline_policy(RulePolicy()), config.TEST_SEEDS)
    rows += [{"method": "Hand-written rule", "tag": "rule", "checkpoint": "-", "run_seed": 0, **ep}
             for ep in res["episodes"]]

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "test_episodes.csv"), index=False)
    keys = ["method", "tag", "checkpoint", "run_seed"]
    per_seed = df.groupby(keys)[METRICS].mean().reset_index()
    per_seed.to_csv(os.path.join(a.out, "per_seed.csv"), index=False)
    agg = per_seed.groupby(keys[:3])[METRICS].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg = agg.reset_index().fillna(0.0)
    agg["n_seeds"] = per_seed.groupby(keys[:3]).size().values
    agg["return_episode_std"] = df.groupby(keys[:3])["return"].std().values
    agg.to_csv(os.path.join(a.out, "final_table.csv"), index=False)
    print(agg[["method", "checkpoint", "return_mean", "return_std", "quality_mean", "cost_mean",
               "dropped_calls_mean"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
