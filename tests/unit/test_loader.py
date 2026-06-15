from pathlib import Path

from deep_research.ingestion.loader import chunk_text, iter_documents


def test_chunk_text_empty():
    assert chunk_text("") == []


def test_chunk_text_short_text_single_chunk():
    text = "hello world"
    chunks = chunk_text(text, chunk_size=1000, overlap=200)
    assert chunks == ["hello world"]


def test_chunk_text_splits_long_text_with_overlap():
    text = "a" * 2500
    chunks = chunk_text(text, chunk_size=1000, overlap=200)
    assert len(chunks) == 3
    assert all(len(c) <= 1000 for c in chunks)


def test_iter_documents_filters_supported_suffixes(tmp_path: Path):
    (tmp_path / "a.md").write_text("hello")
    (tmp_path / "b.txt").write_text("world")
    (tmp_path / "c.bin").write_bytes(b"\x00\x01")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "d.html").write_text("<p>hi</p>")

    docs = iter_documents(tmp_path)
    names = {p.name for p in docs}
    assert names == {"a.md", "b.txt", "d.html"}
