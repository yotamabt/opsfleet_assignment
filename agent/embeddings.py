"""
Embedding factory.

Returns a list[float] for any text using the configured LLM provider:
  - gemini  → Google text-embedding-004 (768-dim)
  - ollama  → configurable model via OLLAMA_EMBED_MODEL (default: nomic-embed-text, 768-dim)

EMBEDDING_DIM must match the model in use. Both defaults above are 768.
If you change the model and its dimension differs, drop and recreate the
golden_knowledge table (docker compose down -v resets everything).
"""

import logging
import os
from functools import lru_cache
from typing import Optional

logger = logging.getLogger(__name__)

EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "768"))


@lru_cache(maxsize=1)
def _get_embedder():
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
        )
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    return GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )


def embed(text: str) -> Optional[list]:
    """Embed text, returning a list[float] or None on failure."""
    try:
        return _get_embedder().embed_query(text)
    except Exception:
        logger.exception("embedding call failed")
        return None
