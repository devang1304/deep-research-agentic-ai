"""Retrieve relevant chunks from a local Chroma corpus."""

from dataclasses import dataclass

from deep_research.ingestion.vectorstore import get_collection
from deep_research.llm.embeddings import get_embedding_client


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk of local document content relevant to a query."""

    text: str
    source: str


def retrieve(query: str, corpus: str, k: int = 5) -> list[RetrievedChunk]:
    """Return the top-`k` chunks from `corpus` most relevant to `query`.

    Returns an empty list if the corpus does not exist or is empty.
    """
    collection = get_collection(corpus)
    if collection.count() == 0:
        return []

    embedder = get_embedding_client()
    query_embedding = embedder.embed_one(query)

    results = collection.query(
        query_embeddings=[query_embedding],  # type: ignore[arg-type]
        n_results=min(k, collection.count()),
    )

    documents = results.get("documents") or [[]]
    metadatas = results.get("metadatas") or [[]]

    chunks = []
    for text, metadata in zip(documents[0], metadatas[0], strict=False):
        source = str((metadata or {}).get("source", "unknown"))
        chunks.append(RetrievedChunk(text=text, source=source))
    return chunks
