# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# MLFP06 — Exercise 2.3: Fine-Tuning Landscape Survey
# ════════════════════════════════════════════════════════════════════════
#
# WHAT YOU'LL LEARN:
#   - Survey all 10 fine-tuning techniques by mechanism and param cost
#   - Build a decision tree for picking the right technique
#   - Visualise the param-efficiency landscape
#   - Apply the decision tree to a Singapore healthcare privacy scenario
#
# PREREQUISITES: Exercises 2.1 and 2.2 (LoRA + adapters)
# ESTIMATED TIME: ~25 min
#
# TASKS:
#   1. THEORY: the 10 techniques in one table
#   2. BUILD: decision tree as a plain function
#   3. VISUALISE: param-cost landscape plot
#   4. APPLY: Singapore hospital — differential privacy SFT decision
#
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import polars as pl
from dotenv import load_dotenv

from shared.mlfp06.ex_2 import OUTPUT_DIR

load_dotenv()

# ════════════════════════════════════════════════════════════════════════
# THEORY — The 10 Techniques
# ════════════════════════════════════════════════════════════════════════
# Fine-tuning methods trade three knobs: param cost, quality ceiling,
# and constraints (privacy, forgetting, multi-task reuse).

# TODO: Build a list of dicts with keys {name, mechanism, params_pct, when}
# for the 10 techniques below. params_pct is a typical share of the weights
# that you train, in percent (illustrative; it depends on your settings):
#   LoRA 0.5, Adapter Layers 3.0, Prefix Tuning 0.1, Prompt Tuning 0.05,
#   Full Fine-Tuning 100.0, LLRD (layer-wise learning-rate decay) 100.0,
#   Progressive Freezing 50.0, Knowledge Distillation 100.0,
#   DP-SGD (private training) 100.0,
#   EWC (penalty on changing important weights) 100.0
# mechanism (how it works) and when (when to choose it) are one short phrase
# each, in your own words.
techniques = ____

techniques_df = pl.DataFrame(techniques)


# ════════════════════════════════════════════════════════════════════════
# TASK 1 — Print the landscape table
# ════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("TASK 1: Fine-tuning landscape — 10 techniques")
print("=" * 70)
print(techniques_df)

# ── Checkpoint 1 ─────────────────────────────────────────────────────────
assert techniques_df.height == 10, "Task 1: should cover all 10 techniques"
print("✓ Checkpoint 1 passed — 10 techniques surveyed\n")


# ════════════════════════════════════════════════════════════════════════
# TASK 2 — BUILD: decision tree as a function
# ════════════════════════════════════════════════════════════════════════


def recommend_technique(
    *,
    has_sensitive_data: bool,
    gpu_memory_gb: float,
    model_size_b: float,
    num_tasks: int,
    small_dataset: bool,
    need_catastrophic_forgetting_guard: bool,
) -> str:
    """Return a recommended fine-tuning technique for the given constraints."""
    # TODO: if has_sensitive_data -> "DP-SGD"
    # TODO: if need_catastrophic_forgetting_guard and num_tasks > 1 -> "EWC"
    # TODO: if model_size_b * 8 > gpu_memory_gb -> "LoRA"  (FT needs ~8x model size)
    # TODO: if num_tasks > 3 -> "Adapter Layers"
    # TODO: if small_dataset -> "Progressive Freezing"
    # TODO: else -> "Full Fine-Tuning"
    ____


# ════════════════════════════════════════════════════════════════════════
# TASK 3 — TRAIN: exercise the decision tree on 5 scenarios
# ════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("TASK 3: Decision tree against 5 scenarios")
print("=" * 70)

scenarios = [
    dict(
        name="Hospital notes classifier",
        has_sensitive_data=True,
        gpu_memory_gb=80,
        model_size_b=7,
        num_tasks=1,
        small_dataset=False,
        need_catastrophic_forgetting_guard=False,
    ),
    dict(
        name="12-tenant SaaS tone adaptation",
        has_sensitive_data=False,
        gpu_memory_gb=24,
        model_size_b=7,
        num_tasks=12,
        small_dataset=False,
        need_catastrophic_forgetting_guard=False,
    ),
    dict(
        name="Research lab 1B model, 40 GB GPU",
        has_sensitive_data=False,
        gpu_memory_gb=40,
        model_size_b=1,
        num_tasks=1,
        small_dataset=False,
        need_catastrophic_forgetting_guard=False,
    ),
    dict(
        name="Continual-learning robotics agent",
        has_sensitive_data=False,
        gpu_memory_gb=40,
        model_size_b=3,
        num_tasks=5,
        small_dataset=False,
        need_catastrophic_forgetting_guard=True,
    ),
    dict(
        name="Small legal firm, 200 examples",
        has_sensitive_data=False,
        gpu_memory_gb=40,
        model_size_b=3,
        num_tasks=1,
        small_dataset=True,
        need_catastrophic_forgetting_guard=False,
    ),
]

for s in scenarios:
    name = s.pop("name")
    rec = recommend_technique(**s)
    print(f"  {name:<40} -> {rec}")

# ── Checkpoint 2 ─────────────────────────────────────────────────────────
assert (
    recommend_technique(
        has_sensitive_data=True,
        gpu_memory_gb=80,
        model_size_b=7,
        num_tasks=1,
        small_dataset=False,
        need_catastrophic_forgetting_guard=False,
    )
    == "DP-SGD"
), "Sensitive data should route to DP-SGD"
print("✓ Checkpoint 2 passed — decision tree covers 5 scenarios\n")


# ════════════════════════════════════════════════════════════════════════
# TASK 4 — VISUALISE: params-vs-use-case landscape
# ════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("TASK 4: Visualise the landscape (log scale)")
print("=" * 70)

names = techniques_df["name"].to_list()
pcts = techniques_df["params_pct"].to_list()

fname = OUTPUT_DIR / "ex2_finetuning_landscape.png"
fname.unlink(missing_ok=True)  # the checkpoint must see THIS run's plot

# TODO: Horizontal log-scale bar plot of names vs pcts, coloured by band
# (<10 steelblue, <80 darkorange, else crimson). Annotate each bar with
# the percentage. Save to fname and close the figure.
____
print(f"  Saved: {fname}")

# ── Checkpoint 3 ─────────────────────────────────────────────────────────
assert fname.exists(), "Landscape plot should exist"
print("✓ Checkpoint 3 passed — landscape visualised\n")


# ════════════════════════════════════════════════════════════════════════
# TASK 5 — APPLY: Singapore hospital — differential-privacy SFT
# ════════════════════════════════════════════════════════════════════════
# SCENARIO (illustrative): A Singapore hospital wants to fine-tune a 7B model on
# 250,000 de-identified discharge summaries under PDPA. De-identified
# is not enough — LLMs memorise. The Data Protection Officer mandates
# a provable (epsilon, delta)-DP guarantee via DP-SGD.
# Trade-off: noticeably slower training (per-example gradients), some
# quality lost vs plain SFT.
# Benefit: formal bound on single-patient influence on final weights.

print("Singapore hospital — DP-SGD decision:")
nurses = 12
overtime_hours_saved_weekly = nurses * 6
overtime_rate_sgd = 130

# TODO: weekly_saving = overtime_hours_saved_weekly * overtime_rate_sgd
# TODO: annual_saving = weekly_saving * 52
weekly_saving = ____
annual_saving = ____
print(f"  Nurses on night shift:      {nurses}")
print(f"  Overtime hours saved/week:  {overtime_hours_saved_weekly}")
print(f"  Weekly saving:              S${weekly_saving:,}")
print(f"  Annual saving (2 sites):    S${annual_saving * 2:,}")
print(f"  Recommended technique:      DP-SGD (optionally + LoRA)")

# ── Checkpoint 4 ─────────────────────────────────────────────────────────
assert annual_saving > 0, "Task 5: hospital should see positive savings"
print("✓ Checkpoint 4 passed — hospital cost/benefit analysed\n")


# ════════════════════════════════════════════════════════════════════════
# REFLECTION
# ════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("  WHAT YOU'VE MASTERED")
print("=" * 70)
print(
    """
  [x] Surveyed all 10 fine-tuning techniques (LoRA, adapters, prefix,
      prompt, full FT, LLRD, progressive freezing, distillation,
      DP-SGD, EWC)
  [x] Built a decision tree mapping constraints to techniques
  [x] Visualised the parameter-cost landscape on a log scale
  [x] Applied the tree to a Singapore hospital DP-SGD scenario
      (illustrative ~S$973k/year saving across two sites)

  KEY INSIGHT: there is no "best" fine-tuning technique.  There is
  only the best technique FOR a specific dataset size, GPU budget,
  privacy constraint, and number of tasks.  The decision tree is how
  you stop defaulting to LoRA out of habit.

  Next: 04_model_merging.py combines fine-tuned models without any
  additional training.
"""
)
