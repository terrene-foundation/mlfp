# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Agents / Streaming Chat Agent
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Build a StreamingChatAgent for real-time responses
# LEVEL: Intermediate
# PARITY: Python-only — no Rust equivalent
# VALIDATES: StreamingChatAgent, StreamingChatConfig, ChatSignature,
#            StreamingStrategy, stream() method
#
# Run: uv run python textbook/python/04-agents/06_streaming_chat.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import asyncio
import os

from dotenv import load_dotenv

load_dotenv()

from kaizen_agents.agents import StreamingChatAgent
from kaizen_agents.agents.specialized.streaming_chat import (
    ChatSignature,
    StreamingChatConfig,
)
from kaizen.core.base_agent import BaseAgent
from kaizen.strategies.streaming import StreamingStrategy

# "offline-demo" is only a label for when no model is configured.
model = os.environ.get("DEFAULT_LLM_MODEL", "offline-demo")

# ── 1. Streaming pattern ──────────────────────────────────────────────
# With streaming, you do not wait for the complete response. You receive
# it in small chunks and show each one at once — a "typing" effect.
#
# StreamingChatAgent has two interfaces:
#   .stream(message)  -> async iterator of text chunks (streaming=True)
#   .run(message=...) -> dict with the full response (streaming=False)
#
# IMPORTANT: in this version of the SDK, stream() does not call a model.
# It yields one fixed sample sentence, whatever message you send. Use this
# tutorial to learn the interface. To stream from a real model, use Delegate
# (see 01_delegate.py).

# ── 2. ChatSignature — minimal chat I/O ───────────────────────────────
# The simplest possible signature: one input, one output.

assert "message" in ChatSignature._signature_inputs
assert "response" in ChatSignature._signature_outputs

# Each field is stored as a dictionary
message_field = ChatSignature._signature_inputs["message"]
assert message_field["required"] is True

# ── 3. StreamingChatConfig — streaming-specific settings ──────────────

config = StreamingChatConfig()

assert config.streaming is True, "Streaming enabled by default"
assert config.chunk_size == 1, "Word-by-word streaming by default"
assert config.temperature == 0.7, "Higher temperature for conversational style"
assert config.max_tokens == 500

# Chunk size controls throughput vs latency:
# (StreamingStrategy counts words, not model tokens.)
#   chunk_size=1  -> word by word (lowest latency, more overhead)
#   chunk_size=5  -> 5 words at a time (balanced)
#   chunk_size=20 -> batch streaming (higher throughput, more latency)

# ── 4. StreamingChatAgent with streaming enabled ──────────────────────

agent = StreamingChatAgent(
    llm_provider="mock",
    model=model,
    streaming=True,
    chunk_size=1,
)

assert isinstance(agent, StreamingChatAgent)
assert isinstance(agent, BaseAgent)
assert isinstance(
    agent.strategy, StreamingStrategy
), "Streaming mode uses StreamingStrategy"
assert agent.chat_config.streaming is True

# ── 5. StreamingChatAgent with streaming disabled ─────────────────────
# When streaming=False, the agent uses the standard BaseAgent execution
# (one model call per .run()). Then .stream() raises ValueError.

sync_agent = StreamingChatAgent(
    llm_provider="mock",
    model=model,
    streaming=False,
)

assert sync_agent.chat_config.streaming is False
assert not isinstance(
    sync_agent.strategy, StreamingStrategy
), "Non-streaming mode uses default strategy"


# stream() requires StreamingStrategy
async def collect(chat_agent: StreamingChatAgent, message: str) -> list[str]:
    """Print each chunk as it arrives and return them all."""
    chunks = []
    async for chunk in chat_agent.stream(message):
        print(chunk, end="", flush=True)  # flush=True shows it immediately
        chunks.append(chunk)
    print()  # Newline after streaming completes
    return chunks


try:
    asyncio.run(collect(sync_agent, "test"))
    assert False, "stream() should raise ValueError without StreamingStrategy"
except ValueError as e:
    assert "StreamingStrategy" in str(e)

# ── 6. Streaming consumption pattern ──────────────────────────────────
# collect() above shows the standard pattern:
# - stream() is an async generator, so read it with `async for`
# - each item is a string: one chunk of the response
# - the loop ends when the response is complete

chunks = asyncio.run(collect(agent, "What is Python?"))
assert len(chunks) > 1, "The response arrives in several pieces"
assert all(isinstance(chunk, str) for chunk in chunks)

# This check shows the limit described in section 1: a different question
# gives the same sample sentence.
assert asyncio.run(collect(agent, "What is 2 + 2?")) == chunks

# ── 7. Non-streaming use ──────────────────────────────────────────────
# To get a model's full answer in one piece, use streaming=False and run():
#
#   chat = StreamingChatAgent(streaming=False)
#   result = chat.run(message="What is AI?")
#   print(result["response"])
#
# NOTE: We do not call run() here because it requires an LLM API key.

# ── 8. Custom chunk size ──────────────────────────────────────────────
# Larger chunk sizes reduce overhead at the cost of latency.

batch_agent = StreamingChatAgent(
    llm_provider="mock",
    model=model,
    streaming=True,
    chunk_size=10,
)

assert batch_agent.chat_config.chunk_size == 10
assert isinstance(batch_agent.strategy, StreamingStrategy)

big_chunks = asyncio.run(collect(batch_agent, "What is Python?"))
assert len(big_chunks) < len(chunks), "Fewer, larger pieces"
assert "".join(big_chunks) == "".join(chunks), "The text is the same"

# ── 9. Environment variable configuration ─────────────────────────────
# All settings can be configured via KAIZEN_* environment variables:
#   KAIZEN_STREAMING=true       -> streaming enabled
#   KAIZEN_CHUNK_SIZE=5         -> 5 words per chunk
#   KAIZEN_LLM_PROVIDER=openai  -> provider selection
#   KAIZEN_MODEL=<model name>   -> model selection
#
# The config reads these at instantiation time.

# ── 10. Node metadata ─────────────────────────────────────────────────

assert StreamingChatAgent.metadata.name == "StreamingChatAgent"
assert "streaming" in StreamingChatAgent.metadata.tags
assert "chat" in StreamingChatAgent.metadata.tags
assert "real-time" in StreamingChatAgent.metadata.tags

print("PASS: 04-agents/06_streaming_chat")
