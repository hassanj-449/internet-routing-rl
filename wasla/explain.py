"""
Step-by-step explanation of one day: which link carried the traffic every 10
minutes, every switch (Ogero -> Private -> 4G ...), dropped calls, and the
Q-value of every link. The "reading" column describes the situation in words;
the decision itself is the link with the highest Q-value.
"""
import numpy as np

from wasla.env import ACTIVITIES, ACT_NAMES, CALL, CAP, IDLE, SHORT_NAMES, STEP_MIN


def _trend(meas_hist, i):
    """Ratio of the last measurement to the one 30 minutes before (noisy)."""
    h = np.array(meas_hist)
    if len(h) < 4:
        return 1.0
    return float(h[-1, i] / max(h[-4, i], 1e-6))


def reading(env_t, act, prev, a, switched, dropped, meas_hist, session_start):
    m = meas_hist[-1]
    name, need = ACTIVITIES[act][0], ACTIVITIES[act][1]
    if dropped:
        return ("CALL DROPPED: changed link during the call" if switched
                else f"CALL DROPPED: {SHORT_NAMES[a]} became too slow")
    if act == IDLE:
        return f"House idle: moves to {SHORT_NAMES[a]}" if switched else f"House idle: stays on {SHORT_NAMES[a]}"
    if act == CALL and not session_start and not switched:
        return f"Keeps the call on {SHORT_NAMES[a]} (switching would drop it)"
    if switched:
        why = f"Moves {SHORT_NAMES[prev]} -> {SHORT_NAMES[a]} for {name.lower()}"
        if _trend(meas_hist, prev) < 0.5:
            why += f": {SHORT_NAMES[prev]} has been falling for 30 min"
        elif m[prev] < need:
            why += f": {SHORT_NAMES[prev]} measures {m[prev]:.1f} Mbps, {need:.0f} needed"
        if a == 4:
            why += " (satellite: fast but $2/GB)"
        return why
    if a == 4:
        return f"Stays on Satellite for {name.lower()}: fast but $2/GB"
    return f"Stays on {SHORT_NAMES[a]} for {name.lower()} ({need:.0f} Mbps needed, measures {m[a]:.1f})"


def explain_episode(env, act_fn, seed, qfun=None):
    obs, _ = env.reset(seed=seed)
    rows, done = [], False
    while not done:
        t = env.t
        prev = env.link
        meas_hist = [x.copy() for x in env.meas[-4:]]
        q = qfun(obs) if qfun else None
        a = act_fn(obs, env)
        act = int(env.activity[t])
        start = bool(env.session_start[t])
        left_before = [1 - min(1, env.used_gb[i] / CAP[i]) for i in (1, 2, 3)]
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        minute = (t * STEP_MIN) % 1440
        row = {
            "step": t, "time": f"{minute // 60:02d}:{minute % 60:02d}", "activity": ACT_NAMES[act],
            "need_mbps": ACTIVITIES[act][1], "link": SHORT_NAMES[a], "link_id": a, "switched": int(info["switched"]),
            "dropped": int(info["dropped"]), "quality": round(info["quality"], 3), "cost_$": round(info["cost"], 4),
            "reward": round(r, 4), "ogero_up": int(env.up[0, t]),
            "private_left_%": round(100 * left_before[0]), "alfa_left_%": round(100 * left_before[1]),
            "touch_left_%": round(100 * left_before[2]),
            "reading": reading(t, act, prev, a, info["switched"], info["dropped"], meas_hist, start),
        }
        for i, n in enumerate(SHORT_NAMES):
            row[f"measured_{n}"] = round(float(meas_hist[-1][i]), 2)
        if q is not None:
            qs = np.sort(q)[::-1]
            row["q_gap"] = round(float(qs[0] - qs[1]), 3)
            for i, n in enumerate(SHORT_NAMES):
                row[f"Q[{n}]"] = round(float(q[i]), 3)
        rows.append(row)
    events = [{"step": r["step"], "time": r["time"], "from": rows[k - 1]["link"] if k else "start", "to": r["link"],
               "why": r["reading"]} for k, r in enumerate(rows) if k == 0 or r["link"] != rows[k - 1]["link"]]
    return rows, events
