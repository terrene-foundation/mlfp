# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""Texts are embedded in small batches, so that no call reaches the time limit."""
from __future__ import annotations

import asyncio

import pytest

from shared.mlfp06 import ex_4


@pytest.mark.parametrize("count", [0, 1, 32, 33, 70])
def test_embed_many_keeps_the_order_and_limits_each_call(monkeypatch, count: int) -> None:
    calls: list[int] = []

    class Embedder:
        async def embed(self, texts: list[str]) -> list[tuple[float, ...]]:
            calls.append(len(texts))
            return [(float(text),) for text in texts]

    monkeypatch.setattr(ex_4, "make_embedder", Embedder)
    vectors = asyncio.run(ex_4.embed_many([str(i) for i in range(count)]))
    assert vectors == [[float(i)] for i in range(count)]
    assert all(size <= 32 for size in calls)
