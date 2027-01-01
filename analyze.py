"""
Figures and analysis for the report.

    python analyze.py

Reads runs/ and results/, writes results/figures/*.png, a GIF and a few CSV/JSON files.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import DQN

from wasla import config
from wasla.baselines import RandomPolicy, RulePolicy
from wasla.env import ACT_NAMES, CALL, DOWNLOAD, SHORT_NAMES, STREAM, WaslaEnv
from wasla.evaluation import baseline_policy, q_values, run_episode, run_episodes, sb3_policy
from wasla.explain import explain_episode
from wasla.plotting import LINK_COLORS, episode_figure, fig_to_array

PALETTE = {1: "#9A6FB0", 4: "#2E7DD7", 8: "#E08A3C"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def load_runs(runs_dir, tag):
    runs = []
    for d in sorted(glob.glob(os.path.join(runs_dir, tag, "seed*"))):
        if os.path.exists(os.path.join(d, "model.zip")):
            runs.append({"dir": d, "info": json.load(open(os.path.join(d, "run_info.json"))),
                         "evals": pd.read_csv(os.path.join(d, "evals.csv")),
                         "progress": pd.read_csv(os.path.join(d, "progress.csv"))})
    return runs


def band(ax, runs, color, label, col="return_mean"):
    n = min(len(r["evals"]) for r in runs)
    steps = runs[0]["evals"]["timesteps"].values[:n]
    Y = np.stack([r["evals"][col].values[:n] for r in runs])
    m, s = Y.mean(0), Y.std(0)
    ax.plot(steps, m, color=color, lw=2, label=f"{label} (mean of {len(runs)} seeds)")
    ax.fill_between(steps, m - s, m + s, color=color, alpha=0.2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    figdir = os.path.join(a.out, "figures")
    os.makedirs(figdir, exist_ok=True)
    notes = {}
    H = config.MAIN_HISTORY

    venv = WaslaEnv(history=H)
    rule_val = run_episodes(venv, baseline_policy(RulePolicy()), config.VALIDATION_SEEDS)["summary"]["return_mean"]
    rand_val = np.mean([run_episodes(venv, baseline_policy(RandomPolicy(s)), config.VALIDATION_SEEDS)["summary"]
                        ["return_mean"] for s in config.TRAIN_SEEDS[:3]])
    notes.update(rule_validation_return=rule_val, random_validation_return=rand_val)

    conds = {h: load_runs(a.runs_dir, f"history{h}") for h in config.HISTORY_CONDITIONS}
    conds = {h: r for h, r in conds.items() if r}
    main_runs = conds[H]

    # 1. learning curves ------------------------------------------------------------
    for zoom in (False, True):
        fig, ax = plt.subplots(figsize=(8, 4.2))
        band(ax, main_runs, PALETTE[H], f"DQN, history {H}")
        if not zoom:
            for r in main_runs:
                ax.plot(r["evals"]["timesteps"], r["evals"]["return_mean"], color=PALETTE[H], lw=0.6, alpha=0.4)
            ax.axhline(rand_val, color="#D64545", ls=":", lw=1.5, label="Random policy")
        else:
            vals = np.concatenate([r["evals"]["return_mean"].values[len(r["evals"]) // 5:] for r in main_runs])
            ax.set_ylim(min(vals.min(), rule_val) - 1.5, max(vals.max(), rule_val) + 1.5)
        ax.axhline(rule_val, color="#3BA55C", ls="--", lw=1.5, label="Hand-written rule")
        ax.set_xlabel("Environment steps (10-minute steps)")
        ax.set_ylabel("Greedy evaluation return\n(10 validation days)")
        ax.set_title("Zoom: DQN vs the hand-written rule" if zoom else
                     "Learning curve: mean ± std over seeds (thin lines = each seed)", loc="left", fontsize=10)
        ax.legend(fontsize=8, frameon=False, loc="lower right")
        fig.tight_layout(); fig.savefig(os.path.join(figdir, "learning_curve_zoom.png" if zoom else "learning_curve.png"), dpi=150)
        plt.close(fig)

    # 2. controlled experiment -------------------------------------------------------
    ft = pd.read_csv(os.path.join(a.out, "final_table.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    for h, runs in conds.items():
        band(axes[0], runs, PALETTE.get(h, "gray"), f"history {h}")
    axes[0].axhline(rule_val, color="#3BA55C", ls="--", lw=1.2, label="Hand-written rule")
    vals = np.concatenate([r["evals"]["return_mean"].values[len(r["evals"]) // 5:] for rs in conds.values() for r in rs])
    axes[0].set_ylim(min(vals.min(), rule_val) - 1.5, max(vals.max(), rule_val) + 1.5)
    axes[0].set_xlabel("Environment steps"); axes[0].set_ylabel("Greedy evaluation return")
    axes[0].legend(fontsize=8, frameon=False, loc="lower right")
    axes[0].set_title("Same seeds, same budget, only the history length changes", loc="left", fontsize=10)
    names, xs = [], 0
    for h in conds:
        for ck, mk in [("final", "o"), ("best", "D")]:
            row = ft[(ft["tag"] == f"history{h}") & (ft["checkpoint"] == ck)]
            if len(row):
                axes[1].errorbar(xs + (0.18 if ck == "best" else -0.18), row["return_mean"].iloc[0],
                                 yerr=row["return_std"].iloc[0], fmt=mk, color=PALETTE[h], ms=8, capsize=4,
                                 mfc="white" if ck == "best" else PALETTE[h])
        names.append(f"history {h}"); xs += 1
    rr = ft[ft["tag"] == "rule"]["return_mean"].iloc[0]
    axes[1].errorbar(xs, rr, yerr=0, fmt="s", color="#3BA55C", ms=8); names.append("Rule")
    axes[1].set_xticks(range(len(names))); axes[1].set_xticklabels(names)
    axes[1].set_ylabel("Test return (30 unseen days)")
    axes[1].set_title("Test set: filled = final model, open = best checkpoint", loc="left", fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "history_experiment.png"), dpi=150); plt.close(fig)

    # 3. stability ------------------------------------------------------------------
    stab = []
    for r in main_runs:
        ev = r["evals"]["return_mean"].values
        stab.append({"seed": r["info"]["seed"], "peak": float(ev.max()),
                     "peak_step": int(r["evals"]["timesteps"].values[ev.argmax()]), "final": float(ev[-1])})
    notes["stability"] = stab
    notes["seed_spread_final_validation"] = float(max(x["final"] for x in stab) - min(x["final"] for x in stab))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for r in main_runs:
        pr = r["progress"]
        if "train/loss" in pr:
            pr = pr.dropna(subset=["train/loss"])
            axes[0].plot(pr["time/total_timesteps"], pr["train/loss"].rolling(10, min_periods=1).mean(), lw=1.1,
                         label=f"seed {r['info']['seed']}")
        pe = r["progress"].dropna(subset=["rollout/exploration_rate"])
        axes[1].plot(pe["time/total_timesteps"], pe["rollout/exploration_rate"], lw=1.4)
    axes[0].set_yscale("log"); axes[0].set_xlabel("Environment steps"); axes[0].set_ylabel("TD loss (smoothed)")
    axes[0].legend(fontsize=8, frameon=False); axes[0].set_title("TD loss per seed", loc="left", fontsize=10)
    axes[1].set_xlabel("Environment steps"); axes[1].set_ylabel("epsilon")
    axes[1].set_title("Exploration rate", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "stability.png"), dpi=150); plt.close(fig)

    # 4. behaviour of the representative agent (median seed on the test set) ----------
    te = pd.read_csv(os.path.join(a.out, "test_episodes.csv"))
    tm = te[(te["tag"] == f"history{H}") & (te["checkpoint"] == "final")]
    sm = tm.groupby("run_seed")["return"].mean().sort_values()
    rep_seed = int(sm.index[len(sm) // 2])
    rep = next(r for r in main_runs if r["info"]["seed"] == rep_seed)
    notes["representative_seed"] = rep_seed
    model = DQN.load(os.path.join(rep["dir"], "model.zip"), device="cpu")
    act_dqn, act_rule = sb3_policy(model), baseline_policy(RulePolicy())
    ek = {"history": H}
    eps = {}
    for s in config.TEST_SEEDS:
        ed, hd = run_episode(WaslaEnv(**ek), act_dqn, s)
        er, hr = run_episode(WaslaEnv(**ek), act_rule, s)
        eps[s] = (ed, hd, er, hr)
    diffs = {s: v[0]["return"] - v[2]["return"] for s, v in eps.items()}
    typical = sorted(diffs, key=diffs.get)[len(diffs) // 2]
    worst = max(eps, key=lambda s: (eps[s][0]["dropped_calls"], -eps[s][0]["return"]))
    notes.update(typical_seed=typical, failure_seed=worst,
                 dqn_better_days=int(sum(d > 0 for d in diffs.values())), n_test=len(diffs))
    for k, s in [("typical", typical), ("failure", worst)]:
        notes[k] = {m: eps[s][0][m] for m in ["return", "cost", "quality", "dropped_calls", "switches"]}
        notes[k + "_rule"] = {m: eps[s][2][m] for m in ["return", "cost", "quality", "dropped_calls", "switches"]}
    for name, s, idx, who in [("episode_dqn", typical, 1, "DQN"), ("episode_rule", typical, 3, "Hand-written rule"),
                              ("failure_case_dqn", worst, 1, "DQN"), ("failure_case_rule", worst, 3, "Hand-written rule")]:
        e = eps[s][idx - 1]
        fig = episode_figure(eps[s][idx], title=f"{who} - test day {s}: return {e['return']:.2f}, cost ${e['cost']:.2f}, "
                                                f"quality {e['quality']:.1f}%, dropped calls {e['dropped_calls']:.0f}")
        fig.savefig(os.path.join(figdir, f"{name}.png"), dpi=150); plt.close(fig)

    try:
        import imageio.v2 as imageio
        hist = eps[typical][1]
        frames = [fig_to_array(episode_figure(hist[: t + 1], title=f"DQN agent - {(t * 10) // 60:02d}:{(t * 10) % 60:02d}"))
                  for t in range(0, len(hist), 2)]
        imageio.mimsave(os.path.join(figdir, "dqn_episode.gif"), frames, duration=0.15, loop=0)
    except Exception as e:
        print("GIF skipped:", e)

    # walkthrough of the typical day (step by step, with Q-values)
    for who, fn, qf in [("dqn", act_dqn, lambda o: q_values(model, o)), ("rule", act_rule, None)]:
        rows, events = explain_episode(WaslaEnv(**ek), fn, typical, qfun=qf)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, f"walkthrough_{who}.csv"), index=False)
        notes[f"walkthrough_{who}_events"] = events[:40]

    # which link for which activity
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.3), sharey=True)
    shares = {}
    for ax, idx, who in [(axes[0], 1, "DQN"), (axes[1], 3, "Hand-written rule")]:
        M = np.zeros((5, 6))
        for s in eps:
            for h in eps[s][idx]:
                M[h["link"], h["activity"]] += 1
        M = M / np.maximum(M.sum(0, keepdims=True), 1)
        shares[who] = M
        im = ax.imshow(M[:, 1:], aspect="auto", cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{100 * M[i, j + 1]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if M[i, j + 1] > 0.6 else "#222")
        ax.set_yticks(range(5)); ax.set_yticklabels(SHORT_NAMES)
        ax.set_xticks(range(5)); ax.set_xticklabels(ACT_NAMES[1:], rotation=20, fontsize=8.5)
        ax.set_title(f"{who}: % of time on each link, per activity", loc="left", fontsize=10)
    fig.colorbar(im, ax=axes, fraction=0.025)
    fig.savefig(os.path.join(figdir, "links_by_activity.png"), dpi=150, bbox_inches="tight"); plt.close(fig)
    notes["dqn_satellite_share_download"] = float(shares["DQN"][4, DOWNLOAD])
    notes["rule_satellite_share_download"] = float(shares["Hand-written rule"][4, DOWNLOAD])

    def drop_causes(idx):
        sw = slow = 0
        for s in eps:
            for h in eps[s][idx]:
                if h["dropped"]:
                    sw += h["switched"] > 0
                    slow += h["switched"] == 0
        return {"dropped_by_switching": int(sw), "dropped_by_slow_link": int(slow)}
    notes["drops_dqn"], notes["drops_rule"] = drop_causes(1), drop_causes(3)

    # 5. Q-values in key states ---------------------------------------------------------
    norm = [8, 25, 30, 20, 70]
    falling = [[8, 25, 30, 20, 70]] * 4 + [[7, 25, 30, 20, 70], [5.5, 25, 30, 20, 70], [4, 25, 30, 20, 70],
                                           [2.4, 25, 30, 20, 70]]
    jam = [[8, 3, 30, 20, 70]] * 8
    states = [
        ("14:00, video call starts, on Ogero, Ogero falling for 40 min", dict(minute=840, activity=CALL, link=0, meas_hist=falling)),
        ("14:00, video call starts, on Ogero, all links steady", dict(minute=840, activity=CALL, link=0, meas_hist=[norm] * 8)),
        ("20:30, streaming, on Private, Private jammed (3 Mbps)", dict(minute=1230, activity=STREAM, link=1, meas_hist=jam)),
        ("20:30, download, Private jammed, Alfa bundle 10% left", dict(minute=1230, activity=DOWNLOAD, link=1,
                                                                    left=(1, 0.1, 1), meas_hist=jam)),
        ("15:00, call going on on Alfa, one low reading on Alfa", dict(minute=900, activity=CALL, link=2,
                                                                     meas_hist=[norm] * 7 + [[8, 25, 9, 20, 70]])),
    ]
    env = WaslaEnv(history=H)
    models = [DQN.load(os.path.join(r["dir"], "model.zip"), device="cpu") for r in main_runs]
    qrows = []
    for desc, st in states:
        o = env.encode(**st)
        q = np.mean([q_values(m, o) for m in models], axis=0)
        qrows.append({"state": desc, **{SHORT_NAMES[i]: round(float(q[i]), 2) for i in range(5)},
                      "greedy": SHORT_NAMES[int(np.argmax(q))]})
    pd.DataFrame(qrows).to_csv(os.path.join(a.out, "q_values_key_states.csv"), index=False)

    # predicted Q at the start vs discounted return obtained (3-day roll-outs, gamma^432 ~ 0.01)
    gamma = config.DQN_PARAMS["gamma"]
    pred, real = [], []
    for s in config.TEST_SEEDS:
        le = WaslaEnv(history=H, days=3)
        o, _ = le.reset(seed=s)
        pred.append(float(np.max(q_values(model, o))))
        G, disc, done = 0.0, 1.0, False
        while not done:
            o, r, t1, t2, _ = le.step(act_dqn(o, le)); G += disc * r; disc *= gamma; done = t1 or t2
        real.append(G)
    pred, real = np.array(pred), np.array(real)
    notes.update(q_start_predicted_mean=float(pred.mean()), q_start_actual_mean=float(real.mean()),
                 q_start_corr=float(np.corrcoef(pred, real)[0, 1]) if pred.std() > 0 else 0.0)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.scatter(real, pred, s=18, color="#2E7DD7")
    lim = [min(real.min(), pred.min()) - 2, max(real.max(), pred.max()) + 2]
    ax.plot(lim, lim, color="gray", ls="--", lw=1, label="perfect prediction")
    ax.set_xlabel("Discounted return obtained"); ax.set_ylabel("max Q(s0, a) predicted")
    ax.set_title("Q at the start vs reality", loc="left", fontsize=10); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "q_start_vs_return.png"), dpi=150); plt.close(fig)

    with open(os.path.join(a.out, "analysis_notes.json"), "w") as f:
        json.dump(notes, f, indent=2, default=float)
    print("analysis written to", a.out)


if __name__ == "__main__":
    main()
