"""Load, chunk, embed and index local documents into a Chroma corpus."""

import hashlib
from pathlib import Path

from pypdf import PdfReader

from deep_research.ingestion.vectorstore import get_collection
from deep_research.llm.embeddings import get_embedding_client
from deep_research.logging import get_logger

logger = get_logger(__name__)

_SUPPORTED_SUFFIXES = {".md", ".txt", ".html", ".htm", ".pdf"}

_CHUNK_SIZE = 1000
_CHUNK_OVERLAP = 200


def _read_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(
    text: str, chunk_size: int = _CHUNK_SIZE, overlap: int = _CHUNK_OVERLAP
) -> list[str]:
    """Split `text` into overlapping fixed-size character chunks."""
    text = text.strip()
    if not text:
        return []

    chunks = []
    step = max(chunk_size - overlap, 1)
    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
    return chunks


def iter_documents(directory: Path) -> list[Path]:
    """Return all supported document files under `directory`."""
    return [
        path
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.suffix.lower() in _SUPPORTED_SUFFIXES
    ]


def ingest_directory(directory: Path, corpus: str) -> int:
    """Ingest all supported documents under `directory` into `corpus`.

    Returns the number of chunks indexed.
    """
    collection = get_collection(corpus)
    embedder = get_embedding_client()

    documents: list[str] = []
    metadatas: list[dict[str, str]] = []
    ids: list[str] = []

    for path in iter_documents(directory):
        try:
            text = _read_text(path)
        except Exception:
            logger.exception("Failed to read document: %s", path)
            continue

        for index, chunk in enumerate(chunk_text(text)):
            chunk_id = hashlib.sha256(f"{path}:{index}".encode()).hexdigest()
            documents.append(chunk)
            metadatas.append({"source": str(path), "chunk_index": str(index)})
            ids.append(chunk_id)

    if not documents:
        logger.warning("No documents found to ingest in %s", directory)
        return 0

    embeddings = embedder.embed(documents)
    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,  # type: ignore[arg-type]
        embeddings=embeddings,  # type: ignore[arg-type]
    )

    logger.info("Ingested %d chunks from %s into corpus '%s'", len(documents), directory, corpus)
    return len(documents)
