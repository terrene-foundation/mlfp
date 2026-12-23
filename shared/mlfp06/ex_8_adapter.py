# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
The Exercise 2.6 adapter, for MLFP06 Exercise 8.1 on a machine where no
adapter has been trained yet (a new Colab machine starts empty).

Same data, settings and seed as 2.6; tests/test_saved_results.py checks
that both hand kailash-align the same training run.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import polars as pl

from shared.mlfp06.ex_2 import build_sft_config, get_base_model_name, load_imdb_sft
from shared.mlfp06.ex_8 import (
    ADAPTER_SEARCH_ROOTS,
    discover_trained_adapters,
    run_async,
)


def train_sft_adapter() -> list[dict[str, Any]]:
    """Train and save the 2.6 adapter; return the adapters now on disk."""
    from datasets import Dataset
    from kailash_align import AlignmentPipeline

    print(
        "Not found: a trained adapter from Exercise 2.6 or 3.3. Training the "
        "Exercise 2.6 adapter now so this notebook works on its own. This needs "
        "a GPU to finish in minutes; without one it can take hours."
    )
    _, train_data, _ = load_imdb_sft()
    # Name the folder here: a notebook has one OUTPUT_DIR, and it is Exercise 8's.
    # Always a new one, so files from an earlier run are kept.
    experiment_dir = ADAPTER_SEARCH_ROOTS[0] / "sft_output"
    attempt = 1
    while experiment_dir.exists():
        attempt += 1
        experiment_dir = ADAPTER_SEARCH_ROOTS[0] / f"sft_output_{attempt}"
    print(f"The adapter will be saved in {experiment_dir}.")
    config = replace(
        build_sft_config(base_model=get_base_model_name(), lora_r=16, lora_alpha=32, num_epochs=3),
        experiment_dir=str(experiment_dir),
    )
    texts = train_data.select(
        (pl.col("instruction") + "\n\n" + pl.col("response")).alias("text")
    )
    run_async(
        AlignmentPipeline(config).train(
            Dataset.from_dict(texts.to_dict(as_series=False)),
            adapter_name="imdb_sentiment_sft_v1",
        )
    )
    return discover_trained_adapters()
