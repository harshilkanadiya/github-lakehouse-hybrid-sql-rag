"""Settings for the retrieval layer (Postgres, embedding model, chunk sizes)."""

from __future__ import annotations

import os

from ingestion.config import DATA_DIR  # also loads .env

WAREHOUSE_PATH = DATA_DIR / "warehouse.duckdb"

# --- Postgres + pgvector ---
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
POSTGRES_USER = os.getenv("POSTGRES_USER", "oss")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "oss")
POSTGRES_DB = os.getenv("POSTGRES_DB", "oss_intel")


def postgres_dsn() -> str:
    return (
        f"host={POSTGRES_HOST} port={POSTGRES_PORT} dbname={POSTGRES_DB} "
        f"user={POSTGRES_USER} password={POSTGRES_PASSWORD}"
    )


# --- Embeddings ---
# BAAI/bge-small-en-v1.5: 384 dimensions, 512-token limit, runs fine on a laptop CPU.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))

# --- Chunking (counted in the embedding model's own tokens) ---
CHUNK_TOKENS = 400  # header + body; leaves room under the model's 512-token limit
CHUNK_OVERLAP_TOKENS = 64
MAX_CHUNKS_PER_DOC = 24  # a few issues paste huge logs; the first ~9k tokens carry the meaning
