"""Single source of truth for the experiment settings."""

DQN_PARAMS = dict(
    learning_rate=5e-4,
    buffer_size=50_000,
    learning_starts=2_000,
    batch_size=64,
    tau=1.0,
    gamma=0.99,
    train_freq=4,
    gradient_steps=1,
    target_update_interval=1_000,
    exploration_fraction=0.3,
    exploration_initial_eps=1.0,
    exploration_final_eps=0.05,
    max_grad_norm=10,
    policy_kwargs=dict(net_arch=[128, 128]),
)

# Which settings differ from the SB3 defaults, and why (copied into the report)
TUNING_NOTES = [
    ("learning_rate", "1e-4 -> 5e-4", "small network and small observation; faster learning stayed stable"),
    ("buffer_size", "1,000,000 -> 50,000", "about 350 days of experience; enough for this task"),
    ("learning_starts", "100 -> 2,000", "fill the buffer with ~14 random days before learning"),
    ("batch_size", "32 -> 64", "less noisy gradients"),
    ("target_update_interval", "10,000 -> 1,000", "short runs need more frequent target updates"),
    ("exploration_fraction", "0.1 -> 0.3", "more exploration: every day is different"),
    ("net_arch", "[64, 64] -> [128, 128]", "set by reasoning, kept from our previous project; not searched"),
    ("gamma", "0.99 (default kept)", "1 step = 10 min, so gamma = 0.99 looks about 16 hours ahead"),
]

TOTAL_STEPS = 300_000         # environment steps per run (about 2,080 days of 10-minute steps)
EVAL_FREQ = 5_000
N_EVAL_EPISODES = 10
N_TEST_EPISODES = 30

VALIDATION_SEEDS = list(range(20_000, 20_000 + N_EVAL_EPISODES))
TEST_SEEDS = list(range(10_000, 10_000 + N_TEST_EPISODES))
TRAIN_SEEDS = [0, 1, 2, 3, 4]  # 5 independent runs per condition (>= 3 required)

# Controlled experiment: only the length of the measurement history changes
HISTORY_CONDITIONS = [1, 4, 8]
MAIN_HISTORY = 4              # the "main" agent reported against the baselines

# Optional reward check: no penalty for dropped calls and no switching cost
LOOPHOLE_KWARGS = dict(drop_penalty=0.0, switch_cost=0.0)
