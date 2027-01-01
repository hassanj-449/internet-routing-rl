"""Shared evaluation helpers for DQN models and baseline policies."""
import numpy as np

METRICS = ["return", "quality", "cost", "dropped_calls", "switches", "stall_steps",
           "gb_ogero", "gb_private", "gb_alfa", "gb_touch", "gb_satellite"]
GB_KEYS = ["gb_ogero", "gb_private", "gb_alfa", "gb_touch", "gb_satellite"]


def sb3_policy(model):
    """Greedy DQN policy (epsilon = 0)."""
    def act(obs, env):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)
    return act


def baseline_policy(policy):
    return lambda obs, env: policy.act(obs, env)


def q_values(model, obs):
    """Q(s, .) predicted by an SB3 DQN model for one observation."""
    import torch
    obs_t, _ = model.policy.obs_to_tensor(np.asarray(obs, dtype=np.float32))
    with torch.no_grad():
        return model.q_net(obs_t).cpu().numpy()[0]


def run_episode(env, act, seed):
    obs, _ = env.reset(seed=seed)
    ep = {m: 0.0 for m in METRICS}
    qw, ww = 0.0, 0.0
    done = False
    while not done:
        a = act(obs, env)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        ep["return"] += r
        ep["cost"] += info["cost"]
        ep["dropped_calls"] += info["dropped"]
        ep["switches"] += info["switched"]
        ep[GB_KEYS[info["link"]]] += info["gb"]
        if info["weight"] > 0:
            qw += info["weight"] * info["quality"]
            ww += info["weight"]
            ep["stall_steps"] += float(info["quality"] < 0.5)
    ep["quality"] = 100.0 * qw / max(ww, 1e-9)       # weighted quality of experience, %
    ep["seed"] = seed
    return ep, list(env.history)


def run_episodes(env, act, seeds):
    episodes = [run_episode(env, act, s)[0] for s in seeds]
    summary = {}
    for m in METRICS:
        vals = np.array([e[m] for e in episodes])
        summary[f"{m}_mean"] = float(vals.mean())
        summary[f"{m}_std"] = float(vals.std())
    return {"episodes": episodes, "summary": summary}
