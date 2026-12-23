# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Align / AlignmentConfig Basics
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Create alignment configurations for different methods
# LEVEL: Basic
# PARITY: Full — Rust has equivalent AlignmentConfig struct
# VALIDATES: AlignmentConfig, method selection, base config, validate()
#
# Run: uv run python textbook/python/07-align/01_alignment_config.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

from kailash_align import (
    METHOD_REGISTRY,
    AlignmentConfig,
    DPOConfig,
    LoRAConfig,
    SFTConfig,
)

# ── 1. Default AlignmentConfig requires a base_model_id ─────────────

# Fine-tuning needs a Hugging Face model id. Set SFT_BASE_MODEL in .env.
# This tutorial does not load the model, so a placeholder name is enough.
model_id = os.environ.get("SFT_BASE_MODEL") or "your-org/your-base-model"

config = AlignmentConfig(
    method="sft",
    base_model_id=model_id,
)

assert config.method == "sft"
assert config.base_model_id == model_id
assert isinstance(config.lora, LoRAConfig), "LoRA config auto-populated"
assert isinstance(config.sft, SFTConfig), "SFT config auto-populated"

# ── 2. Missing base_model_id raises ValueError ─────────────────────

try:
    AlignmentConfig(method="sft", base_model_id="")
    assert False, "Should have raised ValueError"
except ValueError:
    pass  # Expected: base_model_id is required

# ── 3. Invalid method raises ValueError ─────────────────────────────

try:
    AlignmentConfig(method="nonexistent_method", base_model_id=model_id)
    assert False, "Should have raised ValueError"
except ValueError:
    pass  # Expected: unknown training method

# ── 4. Registered methods ───────────────────────────────────────────
# METHOD_REGISTRY lists the names that AlignmentConfig accepts.

assert sorted(METHOD_REGISTRY) == [
    "bco",
    "cpo",
    "dpo",
    "grpo",
    "kto",
    "nash_md",
    "ppo",
    "rloo",
    "sft",
    "xpo",
]

# Use these five. Their trainers come with the TRL library that
# kailash-align installs.
for method_name in ["sft", "dpo", "kto", "grpo", "rloo"]:
    cfg = AlignmentConfig(method=method_name, base_model_id=model_id)
    assert cfg.method == method_name

# Do not use the other five (bco, cpo, nash_md, ppo, xpo). A config accepts
# the names, but training stops with a TrainingError. kailash-align looks
# for their trainers in the main trl package, and the TRL version of this
# course does not have them there.

# ── 5. The special 'sft_then_dpo' combo method ─────────────────────
# sft_then_dpo is not in METHOD_REGISTRY but is valid.

combo_config = AlignmentConfig(
    method="sft_then_dpo",
    base_model_id=model_id,
)
assert combo_config.method == "sft_then_dpo"
assert isinstance(combo_config.sft, SFTConfig)
assert isinstance(combo_config.dpo, DPOConfig)

# ── 6. validate() returns warnings for missing configs ──────────────

grpo_no_reward = AlignmentConfig(
    method="grpo",
    base_model_id=model_id,
)
warnings = grpo_no_reward.validate()
assert any(
    "reward_funcs" in w for w in warnings
), "GRPO without reward_funcs should produce a warning"

# ── 7. validate() returns empty list when config is complete ────────

sft_config = AlignmentConfig(
    method="sft",
    base_model_id=model_id,
)
warnings = sft_config.validate()
assert warnings == [], f"SFT config should be valid, got warnings: {warnings}"

# ── 8. Method-specific configs auto-created on demand ───────────────
# When method="kto" but kto=None, __post_init__ creates a default KTOConfig.

kto_config = AlignmentConfig(method="kto", base_model_id=model_id)
assert kto_config.kto is not None, "KTO config auto-created"

grpo_config = AlignmentConfig(method="grpo", base_model_id=model_id)
assert grpo_config.grpo is not None, "GRPO config auto-created"
assert grpo_config.kto is None, "Only the chosen method gets a config"

# ── 9. get_method_config() dispatches to the right sub-config ───────

cfg = AlignmentConfig(
    method="dpo",
    base_model_id=model_id,
    dpo=DPOConfig(beta=0.2, learning_rate=3e-5),
)
dpo_sub = cfg.get_method_config("dpo")
assert dpo_sub is cfg.dpo
assert dpo_sub.beta == 0.2

# Methods without their own config class fall back to the SFT config
sft_fallback = cfg.get_method_config("cpo")
assert sft_fallback is cfg.sft, "Experimental methods fall back to SFT config"

# ── 10. QLoRA flag (cannot test import without bitsandbytes) ────────

config_no_qlora = AlignmentConfig(
    method="sft",
    base_model_id=model_id,
    use_qlora=False,
)
assert config_no_qlora.use_qlora is False

# ── 11. experiment_dir and local_files_only ─────────────────────────

config_opts = AlignmentConfig(
    method="sft",
    base_model_id=model_id,
    experiment_dir="/tmp/my-experiment",
    local_files_only=True,
    base_model_revision="abc123",
)
assert config_opts.experiment_dir == "/tmp/my-experiment"
assert config_opts.local_files_only is True
assert config_opts.base_model_revision == "abc123"

print("PASS: 07-align/01_alignment_config")
