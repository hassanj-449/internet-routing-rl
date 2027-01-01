"""Baseline policies: a random policy and a simple hand-written rule."""
import numpy as np

from wasla.env import ACTIVITIES, CALL, GAME, IDLE

CHEAPEST_FIRST = [0, 1, 3, 2, 4]   # Ogero, Private, Touch, Alfa, Satellite


class RandomPolicy:
    name = "Random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, env):
        return int(self.rng.integers(0, 5))


class RulePolicy:
    """What a careful person would configure on a multi-WAN router:
    use the cheapest link whose latest speed measurement is enough for what the
    house is doing now; never the satellite for calls or games (too much latency);
    if no link is fast enough, take the fastest one measured. When the house is
    idle, stay on the current link if it is free, else move to the cheapest one.
    The rule looks only at the latest measurement and never plans ahead.
    """
    name = "Hand-written rule"

    def act(self, obs, env):
        t = env.t
        act = int(env.activity[t])
        need = ACTIVITIES[act][1]
        meas = env.meas[-1]
        up = env.up[:, t]
        if act == IDLE:
            return env.link if env.link in (0, 1) and up[env.link] else (0 if up[0] else 1)
        allowed = [i for i in CHEAPEST_FIRST if up[i] and not (act in (CALL, GAME) and i == 4)]
        for i in allowed:
            if meas[i] >= need:
                return i
        return int(max(allowed, key=lambda i: meas[i])) if allowed else 4
