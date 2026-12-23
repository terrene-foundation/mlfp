# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — ML / RL Trainer
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Train reinforcement learning agents using RLTrainer with
#            EnvironmentRegistry and PolicyRegistry.  Covers environment
#            registration, policy configuration, training, evaluation,
#            and Gymnasium environments.
# LEVEL: Advanced
# PARITY: Python-only (kailash-ml has no Rust counterpart)
# VALIDATES: RLTrainer, RLTrainingConfig, RLTrainingResult,
#            EnvironmentRegistry, EnvironmentSpec,
#            PolicyRegistry, PolicySpec, PolicyVersion
#
# NOTE: The training steps need `pip install kailash-ml[rl]`
#       (stable-baselines3).  Without it, everything except training and
#       evaluation still runs, and the script says what it skipped.
#
# Run: uv run python textbook/python/05-ml/16_rl_trainer.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import importlib.util
import tempfile

from kailash_ml import RLError
from kailash_ml.rl import (
    EnvironmentRegistry,
    EnvironmentSpec,
    PolicyRegistry,
    PolicySpec,
    PolicyVersion,
    RLTrainer,
    RLTrainingConfig,
    RLTrainingResult,
)

# ════════════════════════════════════════════════════════════════════════
# Part A: RLTrainingConfig
# ════════════════════════════════════════════════════════════════════════

# ── 1. RLTrainingConfig — defaults and customization ─────────────────

config = RLTrainingConfig()
assert config.algorithm == "PPO"
assert config.policy_type == "MlpPolicy"
assert config.total_timesteps == 100_000
assert config.n_eval_episodes == 10
assert config.eval_freq == 10_000
assert config.seed == 42
assert config.verbose == 0

# Custom config
custom_config = RLTrainingConfig(
    algorithm="DQN",
    policy_type="MlpPolicy",
    total_timesteps=50_000,
    hyperparameters={"learning_rate": 0.001, "buffer_size": 10000},
    n_eval_episodes=5,
    seed=123,
)

assert custom_config.algorithm == "DQN"
assert custom_config.total_timesteps == 50_000
assert custom_config.hyperparameters["learning_rate"] == 0.001

# Serialization
cfg_dict = custom_config.to_dict()
assert cfg_dict["algorithm"] == "DQN"
assert cfg_dict["total_timesteps"] == 50_000
assert cfg_dict["seed"] == 123

# ════════════════════════════════════════════════════════════════════════
# Part B: PolicyRegistry
# ════════════════════════════════════════════════════════════════════════

# ── 2. PolicyRegistry — register specs and versions ──────────────────

policy_reg = PolicyRegistry(root_dir=tempfile.mkdtemp())
assert isinstance(policy_reg, PolicyRegistry)

# Supported algorithms are listed in lower case.  "PPO" and "ppo" both work
# when you name one.
supported = PolicyRegistry.supported_algorithms()
for name in ("ppo", "sac", "dqn", "a2c", "td3", "ddpg"):
    assert name in supported

# ── 3. Register a policy spec ────────────────────────────────────────

ppo_spec = PolicySpec(
    name="cartpole_ppo",
    algorithm="PPO",
    policy_type="MlpPolicy",
    hyperparameters={"learning_rate": 0.0003},
    description="PPO agent for CartPole-v1",
)

policy_reg.register_spec(ppo_spec)
assert "cartpole_ppo" in policy_reg
assert len(policy_reg) == 1

# Retrieve spec
retrieved_spec = policy_reg.get_spec("cartpole_ppo")
assert retrieved_spec is not None
assert retrieved_spec.algorithm == "PPO"
assert retrieved_spec.description == "PPO agent for CartPole-v1"

# List specs
specs = policy_reg.list_specs()
assert len(specs) == 1
assert specs[0].name == "cartpole_ppo"

# Serialization
spec_dict = ppo_spec.to_dict()
assert spec_dict["name"] == "cartpole_ppo"
assert spec_dict["algorithm"] == "PPO"

# ── 4. Register policy versions (trained artifacts) ──────────────────
# RLTrainer does this for you after training.  Here we add two entries by
# hand, with example numbers, to see how versions are stored.

v1 = PolicyVersion(
    name="cartpole_ppo",
    version=1,
    algorithm="PPO",
    artifact_path="/tmp/models/cartpole_ppo_v1",
    mean_reward=200.0,
    std_reward=15.0,
    total_timesteps=50_000,
    metadata={"learning_rate": 0.0003},
)

policy_reg.register_version(v1)

v2 = PolicyVersion(
    name="cartpole_ppo",
    version=2,
    algorithm="PPO",
    artifact_path="/tmp/models/cartpole_ppo_v2",
    mean_reward=450.0,
    std_reward=10.0,
    total_timesteps=100_000,
    metadata={"learning_rate": 0.0001},
)

policy_reg.register_version(v2)

# List versions
versions = policy_reg.list_versions("cartpole_ppo")
assert len(versions) == 2

# Get latest version
latest = policy_reg.get_latest_version("cartpole_ppo")
assert latest is not None
assert latest.version == 2
assert latest.mean_reward == 450.0

# Get specific version
specific = policy_reg.get_version("cartpole_ppo", 1)
assert specific is not None
assert specific.version == 1
assert specific.mean_reward == 200.0

# Non-existent version
missing = policy_reg.get_version("cartpole_ppo", 99)
assert missing is None

# PolicyVersion serialization
pv_dict = v2.to_dict()
assert pv_dict["name"] == "cartpole_ppo"
assert pv_dict["version"] == 2
assert pv_dict["mean_reward"] == 450.0

# ── 5. Edge case: invalid algorithm ──────────────────────────────────

try:
    policy_reg.register_spec(PolicySpec(name="bad", algorithm="INVALID"))
    assert False, "Should reject unknown algorithm"
except RLError as e:
    assert e.reason == "unknown_algorithm"

# ════════════════════════════════════════════════════════════════════════
# Part C: EnvironmentRegistry
# ════════════════════════════════════════════════════════════════════════

# ── 6. EnvironmentSpec — environment configuration ───────────────────
# An environment is the world the agent acts in.  This one is the classic
# CartPole game (balance a pole on a cart), cut off after 100 steps.

env_spec = EnvironmentSpec(
    name="ShortCartPole-v0",
    entry_point="gymnasium.envs.classic_control:CartPoleEnv",
    kwargs={},
    max_episode_steps=100,
    reward_threshold=95.0,
    description="CartPole with a 100-step limit",
)

assert env_spec.name == "ShortCartPole-v0"
assert env_spec.max_episode_steps == 100

spec_dict = env_spec.to_dict()
assert spec_dict["name"] == "ShortCartPole-v0"
assert spec_dict["max_episode_steps"] == 100

# ── 7. EnvironmentRegistry — manages environments ────────────────────
# register() also registers the environment with Gymnasium.  To use your
# own environment class, put its import path in entry_point.

env_reg = EnvironmentRegistry()
assert len(env_reg) == 0

env_reg.register(env_spec)
assert "ShortCartPole-v0" in env_reg
assert len(env_reg) == 1

envs = env_reg.list_environments()
assert len(envs) == 1
assert envs[0].name == "ShortCartPole-v0"

retrieved_env = env_reg.get_spec("ShortCartPole-v0")
assert retrieved_env is not None
assert retrieved_env.description == "CartPole with a 100-step limit"

# make() creates the environment.  Here we play one step by hand.
env = env_reg.make("ShortCartPole-v0")
observation, _ = env.reset(seed=42)
assert observation.shape == (4,)  # Cart position and speed, pole angle and speed
_, reward, _, _, _ = env.step(0)  # Action 0 pushes the cart to the left
assert reward == 1.0  # One point for every step the pole stays up
env.close()

try:
    env_reg.make("NoSuchEnvironment-v0")
    assert False, "Should reject an unknown environment"
except RLError as e:
    assert e.reason == "env_not_resolvable"

# ════════════════════════════════════════════════════════════════════════
# Part D: RLTrainer
# ════════════════════════════════════════════════════════════════════════

# ── 8. RLTrainer — instantiation ─────────────────────────────────────

with tempfile.TemporaryDirectory() as rl_dir:
    trainer = RLTrainer(
        env_registry=env_reg,
        policy_registry=policy_reg,
        root_dir=rl_dir,
    )
    assert isinstance(trainer, RLTrainer)

    # Supported algorithms (static method)
    algos = RLTrainer.supported_algorithms()
    assert "ppo" in algos
    assert "dqn" in algos

    # ── 9. RLTrainer.train() — requires Stable-Baselines3 ────────────
    # Training needs the optional [rl] extra.  With it, this section trains
    # a very small policy.  Without it, train() raises an ImportError that
    # tells you what to install.

    train_config = RLTrainingConfig(
        algorithm="ppo",
        policy_type="MlpPolicy",
        total_timesteps=256,  # Far too few to learn; enough to see the API
        hyperparameters={"n_steps": 128, "batch_size": 64},
        n_eval_episodes=2,
        seed=42,
    )

    if importlib.util.find_spec("stable_baselines3") is not None:
        result = trainer.train(
            env_name="ShortCartPole-v0",
            policy_name="tutorial_cartpole",
            config=train_config,
        )

        assert isinstance(result, RLTrainingResult)
        assert result.policy_name == "tutorial_cartpole"
        assert result.algorithm == "ppo"
        assert result.env_spec == "ShortCartPole-v0"
        assert result.total_timesteps == 256
        assert isinstance(result.episode_reward_mean, float)
        assert isinstance(result.episode_reward_std, float)
        assert result.elapsed_seconds > 0
        assert result.artifact_path is not None

        # Every algorithm reports the same metric names.  A metric that
        # does not apply is None, never a made-up zero.
        assert "reward_mean" in result.metrics
        assert "ep_len_mean" in result.metrics

        # The trained policy was registered in policy_reg
        trained_versions = policy_reg.list_versions("tutorial_cartpole")
        assert len(trained_versions) == 1

        # ── 10. Evaluate a trained policy ─────────────────────────────

        mean_r, std_r = trainer.load_and_evaluate(
            "tutorial_cartpole",
            env_name="ShortCartPole-v0",
            n_episodes=2,
        )
        assert isinstance(mean_r, float)
        assert isinstance(std_r, float)

    else:
        try:
            trainer.train(
                env_name="ShortCartPole-v0",
                policy_name="tutorial_cartpole",
                config=train_config,
            )
            assert False, "Should raise ImportError without Stable-Baselines3"
        except ImportError as e:
            assert "kailash-ml[rl]" in str(e)
        print(
            "  Training skipped: Stable-Baselines3 is not installed "
            "(pip install kailash-ml[rl])"
        )

# ── 11. RLTrainingResult — standalone creation ────────────────────────

manual_result = RLTrainingResult(
    policy_name="demo_policy",
    algorithm="sac",
    env_spec="Pendulum-v1",
    total_timesteps=10_000,
    episode_reward_mean=300.0,
    episode_reward_std=20.0,
    elapsed_seconds=45.2,
    artifact_path="/tmp/demo_policy/model",
)

assert manual_result.episode_reward_mean == 300.0
result_dict = manual_result.to_dict()
assert result_dict["algorithm"] == "sac"
assert result_dict["env_spec"] == "Pendulum-v1"

print("PASS: 05-ml/16_rl_trainer")
