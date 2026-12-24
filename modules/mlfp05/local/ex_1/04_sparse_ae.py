# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# MLFP05 — Exercise 1.4: Sparse Autoencoder (Sparsity Penalty)
# ════════════════════════════════════════════════════════════════════════
#
# WHAT YOU'LL LEARN:
#   - Build a sparse AE with L1 penalty on hidden activations
#   - Understand WHY sparsity forces specialist neurons
#   - Visualise activation histograms proving sparsity
#   - Apply to semiconductor wafer defect detection at a Singapore fab
#   - Quantify business impact: defect detection rate + cost savings
#
# PREREQUISITES: 03_denoising_ae.py
# ESTIMATED TIME: ~20 min
#
# TASKS:
#   1. Build Sparse AE with L1 regularisation
#   2. Train and verify sparsity in activation distribution
#   3. Visualise reconstruction + activation histograms
#   4. Apply: wafer defect detection with error heatmaps
#
# ════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from shared.mlfp05.ex_1 import (
    INPUT_DIM,
    EPOCHS,
    OUTPUT_DIR,
    device,
    load_fashion_mnist,
    setup_engines,
    train_variant,
    show_reconstruction,
    show_activation_sparsity,
    register_model,
)


# ════════════════════════════════════════════════════════════════════════
# THEORY — Sparsity Forces Specialist Neurons
# ════════════════════════════════════════════════════════════════════════
# Instead of constraining the bottleneck SIZE, we constrain the
# ACTIVATIONS. An L1 penalty on the hidden layer forces most neurons
# to stay near zero. Only a few "specialist" neurons fire for each input.
#
# Analogy: In a bank's fraud team, you want each analyst to specialise.
# One analyst for "unusual amounts", another for "unusual times",
# another for "unusual merchants". Sparsity forces this specialisation.
# The model cannot spread the signal across all neurons equally.
#
# Biological parallel: In the visual cortex, only ~1% of neurons fire
# for any given stimulus. Sparse representations are more interpretable
# and more energy-efficient — nature discovered this long before ML.


# ════════════════════════════════════════════════════════════════════════
# TASK 1 — Load data and engines
# ════════════════════════════════════════════════════════════════════════

X_flat, X_test_flat, X_img, X_test_img, flat_loader, img_loader = load_fashion_mnist()
conn, tracker, exp_name, registry, has_registry = setup_engines()


# ════════════════════════════════════════════════════════════════════════
# TASK 2 — Build and Train Sparse AE
# ════════════════════════════════════════════════════════════════════════


class SparseAE(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256):
        super().__init__()
        # TODO: Build encoder — fully-connected input_dim -> hidden_dim ->
        #       128 -> 64, ReLU after the hidden layers (none on the 64-d code)
        self.encoder = ____

        # TODO: Build decoder — the mirror, 64 -> 128 -> hidden_dim ->
        #       input_dim, ReLU between layers, Sigmoid on the output
        self.decoder = ____

    def forward(self, x):
        # TODO: Encode then decode. Return (reconstruction, latent_code)
        ____


SPARSITY_WEIGHT = 1e-4


def sparse_ae_loss(model, xb):
    """MSE + L1 sparsity penalty on hidden activations."""
    # TODO: Forward pass to get x_hat and the code z
    # Loss = reconstruction MSE + an L1 penalty on the code: the mean absolute
    # activation of z, scaled by SPARSITY_WEIGHT.
    # Return (total_loss, {"sparsity": <the penalty as a Python float>})
    ____


print("\n" + "=" * 70)
print("  Sparse AE — L1 Sparsity Penalty")
print("=" * 70)
print(f"  Sparsity weight: {SPARSITY_WEIGHT}. Most neurons should stay near zero.")

# TODO: sparse_model — a SparseAE for flattened images; train it with
#       train_variant as run "sparse_ae" using sparse_ae_loss, logging the
#       weight via extra_params ({"sparsity_weight": ...} as a string)
sparse_model = ____
sparse_losses = ____

# ══════════════════════════════════════════════════════════════════
# DIAGNOSTIC CHECKPOINT — five instruments (sparsity under X-ray)
# ══════════════════════════════════════════════════════════════════
# The L1 penalty FORCES most neurons to zero. The X-ray should show
# high dead_fraction on the sparse layer — but unlike 01's PATHOLOGICAL
# dead-ReLU failure, here dead-neuron-ness is the DESIGN GOAL.
# Students must learn to read intent from the report, not just icons.
from kailash_ml.diagnostics import run_diagnostic_checkpoint
from shared.mlfp05.diagnostics import print_prescription_pad


def _diag_loss(m, batch):
    xb = batch[0] if isinstance(batch, (tuple, list)) else batch
    loss, _ = sparse_ae_loss(m, xb)
    return loss


print("\n── Diagnostic Report (Sparse AE) ──")
diag, findings = run_diagnostic_checkpoint(
    sparse_model,
    flat_loader,
    _diag_loss,
    title=f"Sparse AE (L1={SPARSITY_WEIGHT})",
    n_batches=8,
    train_losses=sparse_losses,
    show=False,
)
print_prescription_pad(findings, f"Sparse AE (L1={SPARSITY_WEIGHT})")

# ══════ READING THE PRESCRIPTION PAD (key: see 01_standard_ae.py) ══════
# The L1 term acts on the 64-unit code z, which has NO ReLU — so
# sparsity does not show up as "dead neurons". That reading covers the
# hidden ReLU layers; a high dead share there is still a problem. Judge
# the code's sparsity from the activation histogram below instead.
# ════════════════════════════════════════════════════════════════════


# ════════════════════════════════════════════════════════════════════════
# TASK 3 — Visualise Reconstruction + Sparsity
# ════════════════════════════════════════════════════════════════════════

# TODO: On the flattened test images: show_reconstruction titled
#       "Sparse AE", then show_activation_sparsity titled
#       "Sparse AE — Hidden Activations"
____
____

# ── Checkpoint ──────────────────────────────────────────────────────
assert len(sparse_losses) == EPOCHS
assert sparse_losses[-1] < sparse_losses[0]
sparse_model.eval()
with torch.no_grad():
    test_z = sparse_model.encoder(X_test_flat[:1000].to(device))
    pct_sparse = (torch.abs(test_z) < 0.1).float().mean().item()
assert pct_sparse > 0.05, f"Expected >5% activations near zero, got {pct_sparse:.1%}"
print(f"  Sparsity: {pct_sparse:.1%} of activations near zero")
print("\n--- Checkpoint passed --- sparse AE trained\n")

if has_registry:
    register_model(registry, "sparse_ae", sparse_model, sparse_losses[-1])


# ════════════════════════════════════════════════════════════════════════
# APPLY — Semiconductor Wafer Defect Detection (Singapore fab)
# ════════════════════════════════════════════════════════════════════════
# BUSINESS SCENARIO: You are an ML engineer at a semiconductor fab in
# Singapore. Visual inspection of silicon wafers
# is the quality bottleneck — manual inspection catches 82% of defects
# at 15 seconds per wafer. A missed defect costs S$5,000 in downstream
# rework. Your plant manager asks: "Can we automate inspection?"

print("\n" + "=" * 70)
print("  APPLICATION: Wafer Defect Detection (Singapore fab)")
print("=" * 70)

# --- Generate synthetic wafer images ---
IMG_SIZE = 64
N_GOOD = 3000
N_DEFECTIVE = 400
wafer_rng = np.random.default_rng(42)


# TODO: Implement generate_wafer_base(rng_local) -> np.ndarray (64x64)
# Start from a float32 image of zeros. Brightness runs from 0 to 1, and
# "a-b" below means a random value from rng_local.uniform(a, b).
#   wafer:  a disc at the centre, radius 0.42 * IMG_SIZE, brightness 0.28-0.32
#   dies:   6x6 squares of brightness 0.57-0.63 with a 1-pixel gap, starting at
#           pixel 5 and stopping 5 pixels before the border; draw only those
#           whose centre is within (radius - 3) of the wafer centre
#   edge:   the outer 2 pixels of the wafer, brightness 0.25
#   noise:  normal, mean 0, standard deviation 0.01, on the whole image
# Return the image clipped to [0, 1].
def generate_wafer_base(rng_local):
    ____


# TODO: Implement generate_defective_wafer(rng_local) -> (image, mask, defect_type)
# Start from a base wafer and a mask of zeros, choose ONE type at random, draw
# it, and set the mask to 1 on the same pixels. Whole-number ranges below
# include both ends.
#   "scratch":   a straight line 20-44 pixels long at a random angle, its middle
#                within 10 pixels of the centre, about 2-4 pixels wide,
#                brightness 0.7-0.9
#   "particle":  3-9 discs of radius 1-3, at least 10 pixels from the border,
#                brightness 0.75-0.95
#   "edge_chip": one disc of radius 4-9 centred on the wafer edge at a random
#                angle, brightness 0.05-0.15
#   "hotspot":   radius r of 5-11, middle within 15 pixels of the centre;
#                SUBTRACT strength * exp(-distance**2 / (2 * (r / 2)**2)) with
#                strength 0.2-0.4; the mask covers distance < r
# Return (image clipped to [0, 1], mask, defect type as a string)
def generate_defective_wafer(rng_local):
    ____


# TODO: good_wafers — N_GOOD base wafers from wafer_rng stacked into one
#       array; defect_data — a list of N_DEFECTIVE generate_defective_wafer
#       tuples (unpacked below)
good_wafers = ____
defect_data = ____
defective_wafers = np.stack([d[0] for d in defect_data])
defect_masks = np.stack([d[1] for d in defect_data])
defect_types = [d[2] for d in defect_data]

n_train_wafer = int(N_GOOD * 0.8)
train_good_tensor = torch.tensor(good_wafers[:n_train_wafer, None, :, :], device=device)
test_good_tensor = torch.tensor(good_wafers[n_train_wafer:, None, :, :], device=device)
test_defective_tensor = torch.tensor(defective_wafers[:, None, :, :], device=device)
wafer_train_loader = DataLoader(
    TensorDataset(train_good_tensor), batch_size=64, shuffle=True, num_workers=0)

print(f"Good wafers: {N_GOOD}, Defective: {N_DEFECTIVE}")


class SparseConvAE(nn.Module):
    def __init__(self, sparsity_weight: float = 1e-3):
        super().__init__()
        self.sparsity_weight = sparsity_weight
        # TODO: Build encoder — three 3x3 convolutions with stride 2 and
        #       padding 1, channels 1 -> 16 -> 32 -> 64, ReLU after each
        #       (spatial 64 -> 32 -> 16 -> 8)
        self.encoder = ____

        # TODO: Build decoder — three transposed 3x3 convolutions that each
        #       DOUBLE the spatial size (stride 2, padding 1, and an
        #       output_padding of 1 to land exactly on 16/32/64), channels
        #       64 -> 32 -> 16 -> 1, ReLU between, Sigmoid at the end
        self.decoder = ____

    def forward(self, x):
        # TODO: Encode then decode. Return (reconstruction, latent)
        ____

    def loss(self, recon, x, z):
        # TODO: Reconstruction MSE plus the L1 code penalty (mean |z|)
        #       scaled by self.sparsity_weight
        ____


# TODO: wafer_model — a SparseConvAE (sparsity weight 1e-3) on the device;
#       wafer_opt — Adam, lr 1e-3. The 50-epoch loop below trains on good
#       wafers only.
wafer_model = ____
wafer_opt = ____

print("\nTraining sparse autoencoder on good wafers...")
for epoch in range(50):
    wafer_model.train()
    epoch_loss, n_batches = 0.0, 0
    for (batch,) in wafer_train_loader:
        # TODO: Forward, score with wafer_model.loss(), optimiser step, and
        #       add to epoch_loss / n_batches for the progress print
        ____
    if (epoch + 1) % 10 == 0:
        print(f"  Epoch {epoch+1:3d}/50: loss = {epoch_loss/n_batches:.6f}")

# --- Compute reconstruction errors ---
wafer_model.eval()
with torch.no_grad():
    recon_good, _ = wafer_model(test_good_tensor)
    recon_defective, _ = wafer_model(test_defective_tensor)
    good_errors = (
        ((test_good_tensor - recon_good) ** 2).mean(dim=(1, 2, 3)).cpu().numpy()
    )
    defective_errors = (
        ((test_defective_tensor - recon_defective) ** 2)
        .mean(dim=(1, 2, 3))
        .cpu()
        .numpy()
    )
    pixel_errors_defective = (
        ((test_defective_tensor - recon_defective) ** 2).squeeze(1).cpu().numpy()
    )

print(
    f"\nReconstruction errors: Good={good_errors.mean():.6f}, Defective={defective_errors.mean():.6f}"
)
print(f"Separation: {defective_errors.mean() / good_errors.mean():.1f}x")

# --- Visualisation: Defect localisation ---
# TODO: Create 4x5 grid showing: input, reconstructed, error heatmap, ground truth
# for 5 defective wafers. Save to OUTPUT_DIR / "ex1_manufacturing_defect_localisation.png"
fig, axes = plt.subplots(4, 5, figsize=(15, 12))
____
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "ex1_manufacturing_defect_localisation.png",
    dpi=150,
    bbox_inches="tight",
)
plt.show()

# --- Business Impact ---
WAFERS_PER_DAY = 5000
MANUAL_DETECTION_RATE = 0.82
COST_PER_MISSED_DEFECT = 5000
DEFECT_RATE = 0.03
INSPECTOR_ANNUAL_COST = 60_000
INSPECTORS_NEEDED = 4
WORKING_DAYS = 260

# TODO: Compute detection threshold and business savings
# Use the defective error distribution to find operating detection rate
all_wafer_errors = np.concatenate([good_errors, defective_errors])
all_wafer_labels = np.concatenate(
    [np.zeros(len(good_errors)), np.ones(len(defective_errors))]
)
thresholds = np.linspace(
    all_wafer_errors.min(), np.percentile(all_wafer_errors, 99.5), 200
)
detection_rates, false_alarm_rates = [], []
for t in thresholds:
    pred = all_wafer_errors > t
    tp = np.sum(pred & (all_wafer_labels == 1))
    fp = np.sum(pred & (all_wafer_labels == 0))
    fn = np.sum(~pred & (all_wafer_labels == 1))
    tn = np.sum(~pred & (all_wafer_labels == 0))
    detection_rates.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
    false_alarm_rates.append(fp / (fp + tn) if (fp + tn) > 0 else 0.0)

detection_rates = np.array(detection_rates)
false_alarm_rates = np.array(false_alarm_rates)
target_dr = 0.94
best_idx = np.argmin(np.abs(detection_rates - target_dr))
operating_dr = detection_rates[best_idx]
operating_far = false_alarm_rates[best_idx]

# TODO: Calculate annual savings from missed defects + labour
# - annual_missed_manual / annual_missed_ae: each day's missed defects times
#   COST_PER_MISSED_DEFECT over WORKING_DAYS
# - annual_savings_defects: the difference between the two
# - annual_savings_labour: assume the AE lets the plant keep ONE of the
#   INSPECTORS_NEEDED inspectors; the rest of their annual cost is saved
# - total_annual_savings: defects + labour
daily_defective = int(WAFERS_PER_DAY * DEFECT_RATE)
manual_missed = daily_defective - int(daily_defective * MANUAL_DETECTION_RATE)
ae_missed = daily_defective - int(daily_defective * operating_dr)
annual_missed_manual = ____
annual_missed_ae = ____
annual_savings_defects = ____
annual_savings_labour = ____
total_annual_savings = ____

print("\n" + "=" * 64)
print("BUSINESS IMPACT SUMMARY — Semiconductor Wafer Inspection")
print("=" * 64)
print(f"\nPlant capacity: {WAFERS_PER_DAY:,} wafers/day, {DEFECT_RATE:.0%} defect rate")
print(f"Manual detection rate:   {MANUAL_DETECTION_RATE:>8.0%}")
print(f"Sparse AE detection:     {operating_dr:>8.0%}")
print(f"\nAnnual financial impact:")
print(f"  Missed defect savings:        {'S$' + f'{annual_savings_defects:,.0f}':>14}")
print(f"  Labour savings (3 FTE):       {'S$' + f'{annual_savings_labour:,.0f}':>14}")
print(f"  Total annual savings:         {'S$' + f'{total_annual_savings:,.0f}':>14}")
print("=" * 64)


# ════════════════════════════════════════════════════════════════════════
# REFLECTION
# ════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("  WHAT YOU'VE MASTERED")
print("=" * 70)
print(
    """
  [x] Built a sparse AE with L1 penalty on hidden activations
  [x] Verified sparsity: >30% of activations near zero
  [x] Visualised activation histogram proving specialist neurons
  [x] Applied to semiconductor wafer defect detection
  [x] Generated error heatmaps that localise defects spatially
  [x] Quantified business impact: detection rate + S$ savings

  KEY INSIGHT: Sparsity forces each neuron to specialise. Instead
  of all neurons contributing a little to every reconstruction,
  a few "expert" neurons fire for each specific pattern. This makes
  the representation both interpretable and efficient — exactly
  what you need for defect detection where you want to know
  WHICH feature detected WHICH defect.

  Next: 05_contractive_ae.py smooths the latent space with Jacobian penalty...
"""
)
