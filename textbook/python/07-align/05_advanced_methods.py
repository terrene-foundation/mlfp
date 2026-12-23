# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Align / Advanced Alignment Methods
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Configure advanced alignment methods (KTO, GRPO, RLOO) and
#            choose between them
# LEVEL: Advanced
# PARITY: Full — Rust has equivalent config structs
# VALIDATES: KTOConfig, GRPOConfig, RLOOConfig, METHOD_REGISTRY metadata
#
# Run: uv run python textbook/python/07-align/05_advanced_methods.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

from kailash_align import (
    METHOD_REGISTRY,
    AlignmentConfig,
    GRPOConfig,
    KTOConfig,
    OnlineDPOConfig,
    ORPOConfig,
    RLOOConfig,
)
from kailash_align.exceptions import TrainingError

# Fine-tuning needs a Hugging Face model id. Set SFT_BASE_MODEL in .env.
# This tutorial does not load the model, so a placeholder name is enough.
model_id = os.environ.get("SFT_BASE_MODEL") or "your-org/your-base-model"

# ── 1. KTOConfig — Unpaired binary feedback ────────────────────────
# KTO works with (prompt, completion, label) triples instead of
# (prompt, chosen, rejected) pairs. Dramatically lowers the data barrier.

kto = KTOConfig()

assert kto.learning_rate == 5e-7, "KTO paper recommends very low LR"
assert kto.beta == 0.1
assert kto.desirable_weight == 1.0
assert kto.undesirable_weight == 1.0
assert kto.max_length == 1024

# Custom KTO with asymmetric weighting
kto_custom = KTOConfig(
    desirable_weight=1.5,
    undesirable_weight=0.5,
    learning_rate=1e-6,
    beta=0.05,
)
assert kto_custom.desirable_weight == 1.5
assert kto_custom.undesirable_weight == 0.5

# Weight validation — must be positive
try:
    KTOConfig(desirable_weight=0.0)
    assert False, "Should have raised ValueError"
except ValueError:
    pass  # Expected: must be positive

try:
    KTOConfig(undesirable_weight=-1.0)
    assert False, "Should have raised ValueError"
except ValueError:
    pass  # Expected: must be positive

# KTO method metadata
kto_method = METHOD_REGISTRY["kto"]
assert kto_method.category == "unpaired"
assert kto_method.requires_preference_data is False
assert kto_method.requires_reward_func is False
assert "prompt" in kto_method.dataset_required_columns
assert "completion" in kto_method.dataset_required_columns
assert "label" in kto_method.dataset_required_columns

# ── 2. GRPOConfig — Online RL with reward functions ────────────────
# GRPO generates completions online and scores them with reward functions.
# Requires reward functions from RewardRegistry.

grpo = GRPOConfig()

assert grpo.num_generations == 4, "Default: 4 completions per prompt"
assert grpo.temperature == 0.7
assert grpo.max_completion_length == 2048
assert grpo.learning_rate == 1e-5
assert grpo.kl_coef == 0.001
assert grpo.use_vllm is False
assert grpo.vllm_gpu_utilization == 0.5

# Custom GRPO for single-GPU training
grpo_custom = GRPOConfig(
    num_generations=8,
    temperature=1.0,
    kl_coef=0.01,
    max_completion_length=1024,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
)
assert grpo_custom.num_generations == 8
assert grpo_custom.temperature == 1.0
assert grpo_custom.kl_coef == 0.01

# num_generations validation
try:
    GRPOConfig(num_generations=0)
    assert False, "Should have raised ValueError"
except ValueError:
    pass  # Expected: must be >= 1

# temperature validation — must be > 0
try:
    GRPOConfig(temperature=0.0)
    assert False, "Should have raised ValueError"
except ValueError:
    pass  # Expected: must be > 0

# kl_coef validation — must be >= 0 and finite
try:
    GRPOConfig(kl_coef=-0.1)
    assert False, "Should have raised ValueError"
except ValueError:
    pass  # Expected: must be >= 0

zero_kl = GRPOConfig(kl_coef=0.0)
assert zero_kl.kl_coef == 0.0, "Zero KL coef is valid (no penalty)"

# vllm_gpu_utilization validation — must be in (0, 1]
try:
    GRPOConfig(vllm_gpu_utilization=0.0)
    assert False, "Should have raised ValueError"
except ValueError:
    pass

try:
    GRPOConfig(vllm_gpu_utilization=1.5)
    assert False, "Should have raised ValueError"
except ValueError:
    pass

# GRPO method metadata
grpo_method = METHOD_REGISTRY["grpo"]
assert grpo_method.category == "online"
assert grpo_method.requires_reward_func is True
assert grpo_method.requires_generation_backend is True
assert "prompt" in grpo_method.dataset_required_columns

# ── 3. RLOOConfig — REINFORCE Leave-One-Out ────────────────────────
# RLOO uses a leave-one-out baseline for variance reduction.
# Same infrastructure as GRPO but different optimization.

rloo = RLOOConfig()

assert rloo.num_generations == 4
assert rloo.temperature == 0.7
assert rloo.kl_coef == 0.001
assert rloo.use_vllm is False

# RLOO shares the same validation rules as GRPO
try:
    RLOOConfig(num_generations=0)
    assert False, "Should have raised ValueError"
except ValueError:
    pass

try:
    RLOOConfig(temperature=0.0)
    assert False, "Should have raised ValueError"
except ValueError:
    pass

# RLOO method metadata
rloo_method = METHOD_REGISTRY["rloo"]
assert rloo_method.category == "online"
assert rloo_method.requires_reward_func is True

# ── 4. KTO, GRPO or RLOO: which one? ───────────────────────────────
# Look at the data you have:
#   pairs (prompt, chosen, rejected)   -> DPO (see 04_dpo_config.py)
#   single answers marked good or bad  -> KTO
#   only prompts, plus a way to score  -> GRPO or RLOO

assert METHOD_REGISTRY["dpo"].requires_preference_data is True
assert METHOD_REGISTRY["kto"].requires_preference_data is False
assert METHOD_REGISTRY["grpo"].requires_reward_func is True

# ── 5. ORPO and Online DPO: use DPO or GRPO instead ────────────────
# You may read about two more methods, ORPO and Online DPO. The TRL library
# keeps their trainers only in trl.experimental, where code can change or
# disappear without notice. kailash-align does not use that part of TRL,
# so AlignmentConfig rejects both names.

for removed_method in ("orpo", "online_dpo"):
    assert removed_method not in METHOD_REGISTRY
    try:
        AlignmentConfig(method=removed_method, base_model_id=model_id)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "Unknown training method" in str(e)

# The classes ORPOConfig and OnlineDPOConfig can still be imported. They
# only point you to the methods that work.
for removed_config in (ORPOConfig(), OnlineDPOConfig()):
    try:
        removed_config.to_trl_config(output_dir="unused")
        assert False, "Should have raised TrainingError"
    except TrainingError as e:
        assert "method='dpo'" in str(e)  # For paired data
        assert "method='grpo'" in str(e)  # For reward functions

# ── 6. bf16/fp16 mutual exclusion on all configs ───────────────────

for ConfigClass in (KTOConfig, GRPOConfig, RLOOConfig):
    try:
        ConfigClass(bf16=True, fp16=True)
        assert False, f"{ConfigClass.__name__} should reject bf16+fp16"
    except ValueError as e:
        assert "bf16" in str(e) and "fp16" in str(e)

# ── 7. All configs are frozen dataclasses ───────────────────────────

for config_obj in (kto, grpo, rloo):
    try:
        config_obj.learning_rate = 999.0  # type: ignore[misc]
        assert False, f"{type(config_obj).__name__} should be frozen"
    except AttributeError:
        pass  # Expected: all frozen

# ── 8. Auto-creation in AlignmentConfig ─────────────────────────────
# When method-specific config is None, AlignmentConfig creates defaults.

for method in ("kto", "grpo", "rloo"):
    cfg = AlignmentConfig(method=method, base_model_id=model_id)
    sub = getattr(cfg, method)
    assert sub is not None, f"{method} config should be auto-created"

# GRPO and RLOO also need reward functions. validate() warns you until you
# name them in reward_funcs. (Names come from the RewardRegistry.)
no_reward = AlignmentConfig(method="grpo", base_model_id=model_id)
assert any("reward_funcs" in w for w in no_reward.validate())

with_reward = AlignmentConfig(
    method="grpo", base_model_id=model_id, reward_funcs=["my_reward"]
)
assert with_reward.validate() == []

print("PASS: 07-align/05_advanced_methods")
