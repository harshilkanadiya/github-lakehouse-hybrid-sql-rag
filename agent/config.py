"""Settings for the agent: the LLM endpoint, SQL safety limits and the abstention threshold."""

from __future__ import annotations

import os

from rag.config import WAREHOUSE_PATH  # noqa: F401  (re-exported; also loads .env)

# --- LLM: any OpenAI-compatible endpoint ---
# Default: Google Gemini's OpenAI-compatible API (free tier key from aistudio.google.com).
# Groq:   LLM_BASE_URL=https://api.groq.com/openai/v1   LLM_MODEL=llama-3.3-70b-versatile
# OpenAI: LLM_BASE_URL=https://api.openai.com/v1        LLM_MODEL=gpt-4.1-mini
# Ollama: LLM_BASE_URL=http://localhost:11434/v1        LLM_MODEL=qwen2.5:7b
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
# Tried in order when the main model fails (e.g. 503 "high demand"), comma-separated.
LLM_FALLBACK_MODELS = [
    m.strip()
    for m in os.getenv("LLM_FALLBACK_MODELS", "gemini-3.1-flash-lite,gemini-3.6-flash").split(",")
    if m.strip()
]
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "60"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
# Optional prices (USD per 1M tokens) to report the cost of each answer; 0 = unknown/free tier.
LLM_PRICE_INPUT_PER_M = float(os.getenv("LLM_PRICE_INPUT_PER_M", "0"))
LLM_PRICE_OUTPUT_PER_M = float(os.getenv("LLM_PRICE_OUTPUT_PER_M", "0"))

# --- Text-to-SQL guardrail ---
ALLOWED_TABLES = frozenset(
    {
        "mart_repo_daily_health",
        "mart_pr_velocity",
        "mart_contributor_retention",
        "dim_target_repos",
    }
)
SQL_ROW_LIMIT = 100
SQL_TIMEOUT_S = 5.0
SQL_MAX_RETRIES = 2  # extra attempts after a failed query, with the error fed back

# --- RAG ---
RAG_TOP_K = 5
# Below this best reranker score the evidence is too weak to answer from: abstain instead.
# Calibrated in Phase 7 (eval/reports/retrieval_ablation.md): keeps 95% of answerable questions
# and refuses 90% of unanswerable ones.
ABSTAIN_SCORE_THRESHOLD = float(os.getenv("ABSTAIN_SCORE_THRESHOLD", "0.10"))

# --- Tracing (Arize Phoenix) ---
# Where traces go, e.g. http://localhost:6006/v1/traces (empty = tracing off).
PHOENIX_COLLECTOR_ENDPOINT = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "")
