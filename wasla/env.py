"""
WaslaEnv: a Gymnasium environment for a smart home router in Lebanon.

The house has five internet connections (uplinks). Every 10 minutes the router
(the agent) chooses which one carries the household traffic:

    0  Ogero DSL         slow, flat price, goes down during power cuts
    1  Private provider  fast, flat price, daily fair-use cap, jammed in the evening
    2  4G Alfa           fast, pay per GB, small daily bundle, signal goes up and down
    3  4G Touch          a bit slower and cheaper than Alfa, smaller bundle
    4  Satellite         very fast and always on, but expensive and with a high latency

Each connection has a speed, a latency, a price per GB and (for three of them) a
daily data limit. The household does different things during the day (browsing,
streaming, video calls, downloads, online games), each with its own needs.

The router only sees *noisy* speed measurements (one quick probe per link every
10 minutes), so a single measurement can be misleading. The observation contains
the last H measurements of every link: the controlled experiment of the project
changes H (1, 4 or 8) to see how much this memory helps DQN.

All speeds, prices and limits are illustrative values chosen for the project,
not official offers of any provider.
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

LINK_NAMES = ["Ogero DSL", "Private provider", "4G Alfa", "4G Touch", "Satellite"]
SHORT_NAMES = ["Ogero", "Private", "Alfa", "Touch", "Satellite"]
MAX_SPEED = np.array([8.0, 25.0, 30.0, 20.0, 80.0])        # Mbps
LATENCY = np.array([30.0, 40.0, 50.0, 60.0, 600.0])         # ms
PRICE = np.array([0.0, 0.0, 0.50, 0.40, 2.0])               # $ per GB (Ogero / private: flat monthly fee)
CAP = np.array([np.inf, 10.0, 3.0, 2.0, np.inf])            # GB per day
THROTTLED = np.array([0.0, 2.0, 0.5, 0.5, 0.0])             # Mbps once the daily cap is used

# Household activities: (name, Mbps needed, max latency in ms, weight in the reward)
ACTIVITIES = [
    ("Idle", 0.0, None, 0.0),
    ("Browsing", 1.0, None, 1.0),
    ("Streaming", 5.0, None, 1.5),
    ("Video call", 3.0, 150.0, 3.0),
    ("Download", 15.0, None, 1.0),
    ("Online game", 1.0, 80.0, 2.0),
]
ACT_NAMES = [a[0] for a in ACTIVITIES]
IDLE, BROWSE, STREAM, CALL, DOWNLOAD, GAME = range(6)

STEP_MIN = 10                     # minutes per step
STEPS_PER_DAY = 24 * 60 // STEP_MIN
GB_PER_MBPS_STEP = STEP_MIN * 60 / 8000.0   # 1 Mbps during 10 min = 0.075 GB
MAX_HISTORY = 8


def _hour_profile(h):
    """Relative chance to start each activity at hour h (idle is the rest)."""
    if h < 7:
        return {BROWSE: 0.03, STREAM: 0.02, DOWNLOAD: 0.02}
    if h < 9:
        return {BROWSE: 0.25, STREAM: 0.05, CALL: 0.05}
    if h < 17:
        return {BROWSE: 0.25, STREAM: 0.08, CALL: 0.15, DOWNLOAD: 0.06, GAME: 0.02}
    if h < 24:
        return {BROWSE: 0.15, STREAM: 0.25, CALL: 0.08, DOWNLOAD: 0.05, GAME: 0.10}
    return {}


DURATION = {BROWSE: (1, 3), STREAM: (3, 12), CALL: (3, 7), DOWNLOAD: (1, 4), GAME: (3, 9)}


class WaslaEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        history: int = 4,
        drop_penalty: float = 3.0,      # reward lost when a video call is dropped
        switch_cost: float = 0.05,      # small cost for every change of link
        money_weight: float = 1.0,      # weight of $ in the reward
        days: int = 1,                  # episode length in days (1 day = 144 steps)
        noise: float = 0.35,             # std of the log-normal measurement noise
        drift_sd: float = 0.25,          # how much link speeds drift during the day
    ):
        super().__init__()
        assert 1 <= history <= MAX_HISTORY
        self.H = int(history)
        self.drop_penalty = drop_penalty
        self.switch_cost = switch_cost
        self.money_weight = money_weight
        self.noise = noise
        self.drift_sd = drift_sd
        self.T = STEPS_PER_DAY * int(days)
        self.action_space = spaces.Discrete(5)
        # time (2) + activity one-hot (6) + demand (1) + current link one-hot (5)
        # + data left on capped links (3) + link up now (5) + H speed measurements per link (5H)
        self.obs_dim = 22 + 5 * self.H
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(self.obs_dim,), dtype=np.float32)

    # ------------------------------------------------------------------ scenario
    def _make_scenario(self):
        rng = self.np_random
        T = self.T + MAX_HISTORY + 6
        hours = (np.arange(T) * STEP_MIN // 60) % 24

        # household activity timeline (one activity at a time)
        act = np.zeros(T, dtype=np.int64)
        t = 0
        while t < T:
            prof = _hour_profile(int(hours[t]))
            r, acc, chosen = rng.random(), 0.0, IDLE
            for a, p in prof.items():
                acc += p
                if r < acc:
                    chosen = a
                    break
            if chosen == IDLE:
                t += 1
                continue
            lo, hi = DURATION[chosen]
            d = int(rng.integers(lo, hi + 1))
            act[t:t + d] = chosen
            t += d
        self.activity = act
        self.session_start = np.zeros(T, dtype=bool)
        self.session_start[0] = act[0] != IDLE
        self.session_start[1:] = (act[1:] != act[:-1]) & (act[1:] != IDLE)

        # link conditions (true speed factor 0..1, availability)
        factor = np.ones((5, T))
        up = np.ones((5, T), dtype=bool)
        # Ogero: power cuts in random blocks
        for _ in range(int(rng.integers(3, 6))):
            s = int(rng.integers(0, T)); d = int(rng.integers(3, 13))
            up[0, s:s + d] = False
        # Private provider: congestion regime, much more likely in the evening
        jam_level = rng.uniform(0.08, 0.2)
        state = 0
        for t in range(T):
            evening = 18 <= hours[t] <= 23
            if state == 0 and rng.random() < (0.12 if evening else 0.01):
                state = 1
            elif state == 1 and rng.random() < (0.04 if evening else 0.15):
                state = 0
            factor[1, t] = jam_level if state else 1.0
        # 4G: good / bad signal regime, independent for Alfa and Touch
        for i in (2, 3):
            bad_level, state = rng.uniform(0.12, 0.3), 0
            for t in range(T):
                if state == 0 and rng.random() < 0.04:
                    state = 1
                elif state == 1 and rng.random() < 0.08:
                    state = 0
                factor[i, t] = bad_level if state else 1.0
        factor[4] = rng.uniform(0.7, 1.0, size=T)
        # slow random drift of every link (weather, neighbours, network load): AR(1) in log-space
        drift = np.zeros((5, T))
        rho, sd = 0.97, self.drift_sd
        drift[:, 0] = rng.normal(0, sd, size=5)
        for t in range(1, T):
            drift[:, t] = rho * drift[:, t - 1] + rng.normal(0, sd * np.sqrt(1 - rho ** 2), size=5)
        factor = factor * np.exp(drift - 0.5 * sd ** 2)
        # warning signs: before a link goes down or gets jammed, its speed falls for
        # about 40 minutes (the exchange's backup battery runs out, the cell fills up...).
        # A single noisy measurement can hide this; a few past measurements show the trend.
        ramp = np.array([0.15, 0.3, 0.5, 0.75])        # 10, 20, 30, 40 min before the event
        for i in range(4):
            bad = (~up[i]) if i == 0 else (factor[i] < 0.5 * MAX_SPEED[i] / MAX_SPEED[i])
            onsets = np.where(bad[1:] & ~bad[:-1])[0] + 1
            for o in onsets:
                for k in range(1, 5):
                    if o - k >= 0 and not bad[o - k]:
                        factor[i, o - k] *= ramp[k - 1]
        self.true_speed = MAX_SPEED[:, None] * factor * up
        self.up = up
        self.hours = hours

    def _measure(self, t):
        """Noisy probe of every link at step t (what the router can see)."""
        speed = self._speed_now(t)
        noise = np.exp(self.np_random.normal(0.0, self.noise, size=5))
        return speed * noise

    def _speed_now(self, t):
        s = self.true_speed[:, t].copy()
        over = self.used_gb >= CAP
        s[over] = np.minimum(s[over], THROTTLED[over])
        return s

    # ------------------------------------------------------------------ API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._make_scenario()
        self.t = 0
        self.used_gb = np.zeros(5)
        self.link = 0
        self.in_call_link = None
        self.history = []
        # warm-up: fill the measurement history
        self.meas = [self._measure(0) for _ in range(MAX_HISTORY)]
        return self._obs(), {}

    def _obs(self):
        t = self.t
        minute = (t * STEP_MIN) % (24 * 60)
        a = int(self.activity[t])
        one_act = np.zeros(6); one_act[a] = 1
        one_link = np.zeros(5); one_link[self.link] = 1
        left = np.array([1 - min(1, self.used_gb[i] / CAP[i]) for i in (1, 2, 3)])
        meas = np.array(self.meas[-self.H:])                     # H x 5
        meas_n = np.log1p(meas) / np.log1p(100.0)                # 0..~1
        obs = np.concatenate([
            [np.sin(2 * np.pi * minute / 1440), np.cos(2 * np.pi * minute / 1440)],
            one_act, [ACTIVITIES[a][1] / 15.0], one_link, left,
            self.up[:, t].astype(float), meas_n.T.reshape(-1),
        ])
        return np.clip(obs, -1.0, 1.0).astype(np.float32)

    def encode(self, minute, activity, link, left=(1, 1, 1), up=(1, 1, 1, 1, 1), meas_hist=None):
        """Build an observation by hand (to inspect Q-values in chosen states).
        meas_hist: list of up to 8 rows (oldest first) of 5 measured speeds in Mbps."""
        one_act = np.zeros(6); one_act[activity] = 1
        one_link = np.zeros(5); one_link[link] = 1
        hist = np.array(meas_hist, dtype=float)[-self.H:]
        if len(hist) < self.H:
            hist = np.vstack([np.repeat(hist[:1], self.H - len(hist), axis=0), hist])
        meas_n = np.log1p(hist) / np.log1p(100.0)
        obs = np.concatenate([[np.sin(2 * np.pi * minute / 1440), np.cos(2 * np.pi * minute / 1440)],
                              one_act, [ACTIVITIES[activity][1] / 15.0], one_link, np.array(left, float),
                              np.array(up, float), meas_n.T.reshape(-1)])
        return np.clip(obs, -1.0, 1.0).astype(np.float32)

    def step(self, action):
        a = int(action)
        t = self.t
        act = int(self.activity[t])
        name, need, max_lat, weight = ACTIVITIES[act]
        speed = self._speed_now(t)
        switched = a != self.link

        # quality of this step (1 = perfect, 0 = nothing works)
        served = min(need, speed[a]) if need > 0 else 0.0
        if need == 0:
            quality = 1.0
        else:
            quality = served / need
            if max_lat is not None and LATENCY[a] > max_lat:
                quality = min(quality, 0.2)      # satellite: the call / game is unusable

        # video call dropped: changing link during a call, or the link dies under it
        dropped = False
        if act == CALL and not self.session_start[t]:
            if switched or served < 0.5 * need:
                dropped = True
        gb = served * GB_PER_MBPS_STEP if need > 0 else 0.02 * GB_PER_MBPS_STEP * MAX_SPEED[a] / 10
        self.used_gb[a] += gb
        cost = PRICE[a] * gb

        reward = (weight * (quality - 1.0) - self.money_weight * cost
                  - self.drop_penalty * dropped - self.switch_cost * switched)

        info = {"quality": quality, "weight": weight, "cost": cost, "dropped": float(dropped),
                "switched": float(switched), "gb": gb, "link": a, "activity": act,
                "served": served, "need": need}
        self.history.append({"t": t, "minute": t * STEP_MIN, "link": a, "activity": act, "quality": quality,
                             "cost": cost, "dropped": float(dropped), "switched": float(switched),
                             "speed": speed.tolist(), "up": self.up[:, t].astype(int).tolist(),
                             "used_gb": self.used_gb.tolist(), "meas": self.meas[-1].tolist(),
                             "reward": reward})
        self.link = a
        self.t += 1
        if self.t % STEPS_PER_DAY == 0:
            self.used_gb[:] = 0.0          # daily bundles and fair-use reset at midnight
        self.meas.append(self._measure(self.t))
        self.meas = self.meas[-MAX_HISTORY:]
        truncated = self.t >= self.T
        return self._obs(), float(reward), False, truncated, info
