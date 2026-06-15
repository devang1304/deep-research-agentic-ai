"""Chroma persistent vector store setup."""

from functools import lru_cache

import chromadb
from chromadb.api.models.Collection import Collection

from deep_research.config import get_settings


@lru_cache
def get_chroma_client() -> chromadb.ClientAPI:
    """Return a cached persistent Chroma client."""
    settings = get_settings()
    return chromadb.PersistentClient(path=settings.chroma_persist_dir)


def get_collection(corpus: str) -> Collection:
    """Return (creating if necessary) the Chroma collection for `corpus`."""
    client = get_chroma_client()
    return client.get_or_create_collection(name=corpus)
