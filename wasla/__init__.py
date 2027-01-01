from gymnasium.envs.registration import register

from wasla.env import WaslaEnv, LINK_NAMES, SHORT_NAMES  # noqa: F401

register(id="Wasla-v0", entry_point="wasla.env:WaslaEnv")
