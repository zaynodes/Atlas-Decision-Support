"""Settings in one place. Everything can be overridden with environment variables."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("ATLAS_RAG_DATA", ROOT / "data"))
INDEX_DIR = Path(os.environ.get("ATLAS_RAG_INDEX", ROOT / "index"))
LOG_DIR = Path(os.environ.get("ATLAS_RAG_LOGS", ROOT / "logs"))

# Chunking (measured in words)
CHUNK_WORDS = int(os.environ.get("ATLAS_RAG_CHUNK_WORDS", "110"))
CHUNK_OVERLAP = int(os.environ.get("ATLAS_RAG_CHUNK_OVERLAP", "25"))

# Retrieval
TOP_K = int(os.environ.get("ATLAS_RAG_TOP_K", "4"))

# Models
EMBEDDING_MODEL = os.environ.get("ATLAS_RAG_EMBEDDER", "sentence-transformers/all-MiniLM-L6-v2")
LLM_MODEL = os.environ.get("ATLAS_RAG_MODEL", "claude-sonnet-5-5")

# Roles. Mirrors Atlas: the public chat must never see internal documents.
ROLES = {"public": {"public"}, "internal": {"public", "internal"}}
