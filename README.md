# Wasla: internet routing with reinforcement learning

Many Lebanese homes have several internet connections, and each one fails in its own way: power
cuts, evening congestion, data limits. This project trains an agent that picks which connection to
use every 10 minutes, so that video calls don't drop and the bill stays low.

It has two parts:

1. **`Wasla-v0`**, a new [Gymnasium](https://gymnasium.farama.org/) environment that simulates a
   home with five connections.
2. **A DQN agent** (Deep Q-Network, from Stable-Baselines3) trained on it, and compared with a
   hand-written rule and a random policy.

![One simulated day with the DQN agent](results/figures/dqn_episode.gif)

## Results

30 simulated test days, never used in training or validation. DQN is the average of 5 training
runs, using the final model of each run.

| Policy | Return (higher is better) | Cost per day | Dropped calls per day | Quality |
|---|---|---|---|---|
| **DQN** (sees the last 4 measurements) | **-7.04 ± 0.88** | **$1.97** | **0.53** | 98.4% |
| Hand-written rule | -10.48 | $4.63 | 1.37 | **99.5%** |
| Random | -108.41 ± 1.22 | $14.86 | 13.01 | 70.2% |

Compared with the rule, the agent costs **57% less** and drops **61% fewer calls**, for 1.2 points
less quality.

![Learning curve of DQN against the hand-written rule](results/figures/learning_curve_zoom.png)

## The five connections

| Connection | Max speed | Latency | Price | Daily limit | How it fails |
|---|---|---|---|---|---|
| Ogero DSL | 8 Mbps | 30 ms | flat | none | Down during power cuts |
| Private provider | 25 Mbps | 40 ms | flat | 10 GB | Jammed in the evening |
| 4G Alfa | 30 Mbps | 50 ms | $0.50/GB | 3 GB | Signal goes bad for a while |
| 4G Touch | 20 Mbps | 60 ms | $0.40/GB | 2 GB | Signal goes bad for a while |
| Satellite | 80 Mbps | 600 ms | $2.00/GB | none | Never down, but too slow to respond for calls |

All speeds, prices and limits are illustrative values, not official offers of any provider.

**What the agent sees:** the time, the current activity, the connection in use, the data left, which
connections are up, and the last few noisy speed measurements.

**Reward:** `weight × (quality - 1) - $ spent - 3 × (call dropped) - 0.05 × (connection changed)`

## What we learned

- **More memory did not clearly help.** We trained agents that see 1, 4 or 8 past measurements. The
  differences between them are smaller than the spread between training runs.
- **The penalties matter.** Without the penalties for dropped calls and for switching, the agent
  drops 2.5 calls a day instead of 0.53.
- **The agent does not save data for later.** On its worst test day it used up its daily limits
  early, then had only one usable connection left during an afternoon power cut.

## Limits

- Everything is simulated. Nothing was tested on a real router or with real network data.
- The warning signs before a failure (speed falling for 40 minutes) are a modelling choice.
- The router uses one connection at a time, while real ones can split traffic.
- Five training runs per setting is still a small number.

The [full report](results/report.pdf) has the details, including every single run.

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/Mac: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Run everything

```bash
python run_all.py --quick                       # 1-2 minute smoke test (results meaningless)
python run_all.py --jobs 3 --with-loophole      # the real experiment (20 runs), then results/report.pdf
```

`--jobs` = runs trained in parallel (number of CPU cores minus one is a good choice).
If it stops halfway: run the missing `train.py` commands, then `python run_all.py --skip-training`.

## Live demo window (GUI)

```bash
python demo.py --agent compare       # DQN and the hand-written rule on the same test day
python demo.py --day 10012 --history 8 --seed 2
python demo.py --agent compare --save demo.gif   # save an animation for the video
```

The window shows the five links (in use / down / measured speed / price / data left), the
router, the house activity and its quality, the Q-value of each link, the last measured
speeds (yellow = what the agent sees), and the day so far (cost, dropped calls, quality).
Buttons: Play/Pause, step, restart, previous/next test day, history 1/4/8, seed 0-4,
agent DQN / Rule / Compare. Keys: SPACE, LEFT, RIGHT, R.

## Run pieces by hand

```bash
python train.py --history 4 --seed 0            # one run -> runs/history4/seed0/
python train.py --history 4 --seed 0 --loophole # reward check: no call / switch penalty
python evaluate.py                              # test set -> results/final_table.csv
python analyze.py                               # figures  -> results/figures/
python make_report.py                           # report   -> results/report.pdf
```

## Files

| File | What it does |
|---|---|
| `wasla/env.py` | The Gymnasium environment (links, activities, noisy measurements, reward) |
| `wasla/baselines.py` | Random policy and hand-written rule |
| `wasla/config.py` | All DQN settings, seeds, step budget, experiment conditions |
| `wasla/evaluation.py` | Runs episodes and computes metrics (return, quality, cost, dropped calls...) |
| `wasla/explain.py` | Step-by-step walkthrough of a day, with the Q-value of every link |
| `wasla/plotting.py` | Plot of one day (activity, link used, dropped calls, data left, cost) |
| `train.py` / `evaluate.py` / `analyze.py` / `make_report.py` / `run_all.py` | The pipeline |
| `demo.py` | Live demo window |

## Seeds

Training runs: 0-4 (`TRAIN_SEEDS`) · validation days: 20000-20009 · test days: 10000-10029
(never used in training or validation). Every figure and table can be regenerated from the
saved models in `runs/` with `python run_all.py --skip-training`.

## Using the environment directly

```python
import gymnasium as gym
import wasla  # registers Wasla-v0

env = gym.make("Wasla-v0", history=4)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(2)   # 2 = use 4G Alfa
```

## Credits

Made by a team of three students for the Artificial Intelligence course at ESIB, Saint Joseph
University of Beirut (December 2026).
