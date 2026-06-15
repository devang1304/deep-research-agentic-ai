"""Local embedding model wrapper, used for chunking/indexing local documents."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from deep_research.config import Settings, get_settings


class EmbeddingClient:
    """Wraps a local sentence-transformers model for text embeddings."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._model = SentenceTransformer(self._settings.embedding_model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return an embedding vector for each input text."""
        vectors = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return [vector.tolist() for vector in vectors]

    def embed_one(self, text: str) -> list[float]:
        """Return an embedding vector for a single input text."""
        return self.embed([text])[0]


@lru_cache
def get_embedding_client() -> EmbeddingClient:
    """Return a cached EmbeddingClient instance.

    The underlying model is loaded lazily on first use and reused thereafter.
    """
    return EmbeddingClient()
