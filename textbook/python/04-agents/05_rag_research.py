# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""
# ════════════════════════════════════════════════════════════════════════
# Kailash SDK Textbook — Agents / RAG Research Agent
# ════════════════════════════════════════════════════════════════════════
# OBJECTIVE: Build a RAGResearchAgent for retrieval-augmented generation
# LEVEL: Intermediate
# PARITY: Python-only — no Rust equivalent
# VALIDATES: RAGResearchAgent, RAGConfig, RAGSignature, custom vector
#            store, semantic search interface, document management,
#            convergence detection
#
# Nothing is downloaded and no API key is needed. Section 5 explains the
# model that the default vector store would download, and what replaces it.
#
# Run: uv run python textbook/python/04-agents/05_rag_research.py
# ════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import os
import re
import zlib

import numpy as np
from dotenv import load_dotenv

load_dotenv()

from kaizen_agents.agents import RAGResearchAgent
from kaizen_agents.agents.specialized.rag_research import (
    RAGConfig,
    RAGSignature,
    SAMPLE_AI_DOCUMENTS,
)
from kaizen.core.base_agent import BaseAgent
from kaizen.retrieval.vector_store import SimpleVectorStore
from kaizen.strategies.multi_cycle import MultiCycleStrategy

# "offline-demo" is only a label for when no model is configured.
model = os.environ.get("DEFAULT_LLM_MODEL", "offline-demo")

# ── 1. RAG pattern: Retrieve + Augment + Generate ─────────────────────
# RAG agents combine vector search with LLM generation:
#   1. RETRIEVE: Semantic search over a document corpus
#   2. AUGMENT: Inject relevant documents into the LLM context
#   3. GENERATE: LLM synthesizes an answer with source attribution
#
# RAGResearchAgent is an autonomous agent (MultiCycleStrategy) that
# can iteratively refine its search: query -> fetch -> analyze -> refine.

# ── 2. RAGSignature — retrieval-augmented output ──────────────────────

assert "query" in RAGSignature._signature_inputs

assert "answer" in RAGSignature._signature_outputs
assert "sources" in RAGSignature._signature_outputs
assert "confidence" in RAGSignature._signature_outputs
assert "relevant_excerpts" in RAGSignature._signature_outputs
assert (
    "tool_calls" in RAGSignature._signature_outputs
), "tool_calls says whether more research is needed"

# ── 3. RAGConfig — retrieval-specific settings ────────────────────────

config = RAGConfig()

assert config.top_k_documents == 3, "Retrieve top 3 documents by default"
assert config.similarity_threshold == 0.3, "Minimum similarity score"
assert config.embedding_model == "all-MiniLM-L6-v2", "Default embedding model"
assert config.max_cycles == 15, "Research may need many cycles"
assert config.mcp_enabled is True, "Autonomous agents discover MCP tools"

# Custom retrieval configuration
custom_config = RAGConfig(
    top_k_documents=5,
    similarity_threshold=0.4,
    embedding_model="all-mpnet-base-v2",
    max_cycles=20,
)
assert custom_config.top_k_documents == 5
assert custom_config.similarity_threshold == 0.4

# ── 4. Sample documents (built-in knowledge base) ─────────────────────
# RAGResearchAgent ships with sample AI documents for testing.
# In production, you provide your own document corpus.

assert len(SAMPLE_AI_DOCUMENTS) == 5

doc_ids = {doc["id"] for doc in SAMPLE_AI_DOCUMENTS}
assert "doc1" in doc_ids  # Machine Learning
assert "doc2" in doc_ids  # Deep Learning
assert "doc3" in doc_ids  # NLP
assert "doc4" in doc_ids  # Computer Vision
assert "doc5" in doc_ids  # Reinforcement Learning

# Every document has id, title, content
for doc in SAMPLE_AI_DOCUMENTS:
    assert "id" in doc
    assert "title" in doc
    assert "content" in doc
    assert len(doc["content"]) > 50, "Documents have substantial content"

# ── 5. The vector store and its embedding model ───────────────────────
# To search by meaning, a vector store turns each text into a list of
# numbers, called an embedding. Texts with similar numbers count as similar.
#
# By default the agent creates a SimpleVectorStore that uses the embedding
# model "all-MiniLM-L6-v2". The first time you add documents, that model is
# downloaded from Hugging Face (about 90 MB). Without internet it fails.
# Creating the store does not download anything yet:

default_store = SimpleVectorStore()
assert default_store.embedding_model_name == "all-MiniLM-L6-v2"
assert default_store.embeddings_model is None, "Loaded only when first needed"

# To avoid the download, we give the store our own small embedder. It needs
# one method, encode(), that returns one row of numbers per text.


class WordCountEmbedder:
    """Counts the words of each text. No download, but no meaning either."""

    size = 2048

    def encode(self, texts, convert_to_numpy=True, show_progress_bar=False):
        vectors = np.zeros((len(texts), self.size))
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                column = zlib.crc32(word.encode()) % self.size
                vectors[row, column] += 1
        return vectors


store = SimpleVectorStore(embedding_model="word-count")
store.embeddings_model = WordCountEmbedder()  # Already set, so no download
store.add_documents(SAMPLE_AI_DOCUMENTS)

# search() returns the best matches first, each with a similarity score.
# Matches below similarity_threshold are left out.
hits = store.search("neural networks with multiple layers", top_k=3)
for hit in hits:
    print(f"{hit['id']} {hit['title']}: {hit['similarity']:.2f}")
assert hits[0]["id"] == "doc2", "Deep Learning Fundamentals"
assert hits[0]["similarity"] >= 0.3, "The default threshold"

# Our embedder only finds shared words. This question is about computer
# vision, but uses none of the words in that document, so nothing is found.
# A real embedding model is trained to match texts by meaning.
assert store.search("how do computers see", top_k=3) == []

# ── 6. RAGResearchAgent instantiation ─────────────────────────────────
# Pass the store with vector_store=. The agent then uses it as it is, and
# does not add the sample documents or load an embedding model.
#
# To use the default semantic search instead, leave vector_store out:
#
#   agent = RAGResearchAgent(model=model)   # Downloads the embedding model

agent = RAGResearchAgent(
    llm_provider="mock",
    model=model,
    vector_store=store,
)

assert isinstance(agent, RAGResearchAgent)
assert isinstance(agent, BaseAgent)
assert isinstance(
    agent.strategy, MultiCycleStrategy
), "RAG MUST use MultiCycleStrategy for autonomous research"

# ── 7. Document management ────────────────────────────────────────────
# You can add documents through the agent, search them, and clear them.

assert agent.vector_store is store
assert agent.get_document_count() == 5, "The sample documents we added"

# Add a custom document
agent.add_document(
    doc_id="doc6",
    title="Quantum Computing",
    content="Quantum computing uses quantum mechanics principles such as "
    "superposition and entanglement to perform computations that would be "
    "intractable for classical computers.",
)
assert agent.get_document_count() == 6

# The new document can be found at once
found = agent.vector_store.search("superposition and entanglement", top_k=1)
assert found[0]["id"] == "doc6"

# Clear all documents
agent.clear_documents()
assert agent.get_document_count() == 0

# ── 8. Convergence detection for research ─────────────────────────────
# Convergence means the agent decides it can stop. RAG uses the same rule
# as ReAct:
# tool_calls non-empty -> continue researching
# tool_calls empty     -> research complete

# Research in progress (needs more sources)
result_researching = {
    "tool_calls": [{"name": "web_search", "params": {"query": "deep learning"}}],
}
assert agent._check_convergence(result_researching) is False

# Research complete (no more tools needed)
result_done = {"tool_calls": [], "confidence": 0.9}
assert agent._check_convergence(result_done) is True

# Malformed tool_calls -> stop for safety
result_malformed = {"tool_calls": "not a list"}
assert agent._check_convergence(result_malformed) is True

# Subjective fallback: high confidence + comprehensive depth
result_subjective = {"confidence": 0.9, "research_depth": "comprehensive"}
assert agent._check_convergence(result_subjective) is True

# Default: converged (safe fallback)
assert agent._check_convergence({}) is True

# ── 9. Input validation ───────────────────────────────────────────────

empty_result = agent.run(query="")
assert empty_result["error"] == "INVALID_INPUT"
assert empty_result["sources"] == []
assert empty_result["confidence"] == 0.0

# If no document is similar enough, the agent does not call the model.
# (We cleared the store above, so nothing can match.)
no_match = agent.run(query="What is machine learning?")
assert no_match["error"] == "NO_DOCUMENTS"
assert no_match["sources"] == []

# ── 10. Return structure ──────────────────────────────────────────────
# RAGResearchAgent.run() returns:
# {
#     "answer": "Machine learning is a subset of AI...",
#     "sources": ["doc1", "doc2"],
#     "confidence": 0.85,
#     "relevant_excerpts": [
#         {
#             "title": "Introduction to Machine Learning",
#             "excerpt": "Machine learning is a subset of...",
#             "similarity": 0.87,
#         }
#     ],
#     "retrieval_quality": 0.82,  # average similarity
# }
#
# NOTE: Full run() requires an LLM API key and a populated vector
# store. The above documents the return format.

# ── 11. Node metadata ─────────────────────────────────────────────────

assert RAGResearchAgent.metadata.name == "RAGResearchAgent"
assert "rag" in RAGResearchAgent.metadata.tags
assert "vector-search" in RAGResearchAgent.metadata.tags
assert "semantic" in RAGResearchAgent.metadata.tags

print("PASS: 04-agents/05_rag_research")
