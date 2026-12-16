from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.retrieval import (
    CHUNK_SIZE,
    DOCS_EXPECTED,
    EMBED_DIM_EXPECTED,
    NORM_TOL,
    build_collection,
    chunk_corpus,
    collection_uses_cosine,
    dense_query,
    direct_cosine_similarity,
    embedding_assertions,
    encode_corpus,
    extract_category,
    get_persistent_client,
    load_policy_corpus,
    measure_lengths,
    open_collection,
    recursive_character_split,
    verify_collection,
)

REPORT_PATH = ROOT / "reports" / "partD_support_assistant.md"
TASK2_HEADING = "## Task 2 - Retrieval index"
TASK1_HEADING = "## Task 1 - Prompt-engineered ticket triage"


def make_temp_store() -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="partd_idx_"))
    return tmp / "chroma_store"


def cleanup(store: Path) -> None:
    shutil.rmtree(store.parent, ignore_errors=True)


def check_corpus_preparation(docs):
    assert len(docs) == DOCS_EXPECTED
    ids = [d.doc_id for d in docs]
    assert len(set(ids)) == len(ids)
    for d in docs:
        assert d.text.strip()
        assert d.indexed_text == f"{d.doc_id}: {d.text}"
        assert d.indexed_text.startswith(d.doc_id + ": ")


def check_category_extraction():
    assert extract_category("ZPOL-RF-01") == "RF"
    assert extract_category("ZPOL-GC-04") == "GC"
    assert extract_category("ZPOL-DL-02") == "DL"
    for bad in ["XYZ-RF-01", "ZPOL-1-01", "ZPOL-"]:
        try:
            extract_category(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad}")


def check_measured_lengths(docs):
    lengths = measure_lengths(docs)
    assert lengths["max_policy_text_chars"] == 130
    assert lengths["max_indexed_text_chars"] == 142
    assert lengths["max_indexed_text_chars"] > lengths["max_policy_text_chars"]


def check_splitter(docs):
    assert recursive_character_split("short text", CHUNK_SIZE) == ["short text"]
    long_text = "sentence. " * 100
    chunks = recursive_character_split(long_text, 300)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
    chunking = chunk_corpus(docs, chunk_size=300)
    assert chunking["all_single_policy_text"] is True
    assert chunking["all_single_indexed"] is True
    assert chunking["max_policy_chunks"] == 1
    assert chunking["max_indexed_chunks"] == 1
    assert chunking["chunk_size"] == 300


def check_embeddings(embeddings):
    checks = embedding_assertions(embeddings)
    assert checks["shape"] == (DOCS_EXPECTED, EMBED_DIM_EXPECTED)
    assert checks["finite"] is True
    assert checks["max_norm_error"] <= NORM_TOL
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.all(np.abs(norms - 1.0) <= NORM_TOL)
    try:
        embedding_assertions(embeddings[:5])
    except ValueError:
        pass
    else:
        raise AssertionError("expected shape assertion failure")
    bad = embeddings.copy()
    bad[0, 0] = np.nan
    try:
        embedding_assertions(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("expected finite assertion failure")


def check_persist_reopen_and_rebuild(docs, embeddings):
    store = make_temp_store()
    try:
        info = build_collection(docs, embeddings, chroma_path=store, reset=True)
        assert info["count"] == DOCS_EXPECTED

        collection = open_collection(chroma_path=store)
        assert collection_uses_cosine(collection)
        verify = verify_collection(collection, docs)
        assert verify["count"] == DOCS_EXPECTED
        assert verify["ids_match"] and verify["texts_match"] and verify["metadata_match"]

        client2 = get_persistent_client(store)
        collection2 = client2.get_collection("help_center_policies")
        verify2 = verify_collection(collection2, docs)
        assert verify2["count"] == DOCS_EXPECTED

        build_collection(docs, embeddings, chroma_path=store, reset=True)
        second = open_collection(chroma_path=store).count()
        assert second == DOCS_EXPECTED
        assert second == info["count"]
    finally:
        cleanup(store)


def check_cosine_query(docs, embeddings):
    store = make_temp_store()
    try:
        build_collection(docs, embeddings, chroma_path=store, reset=True)
        collection = open_collection(chroma_path=store)

        query = "What is the refund policy for a cancelled order?"
        rf_count = sum(1 for d in docs if d.category == "RF")
        assert rf_count == 3
        rows = dense_query(query, collection, top_k=5, where={"category": "RF"})
        assert len(rows) == rf_count
        for r in rows:
            assert r["metadata"]["category"] == "RF"
            assert abs(r["similarity"] - (1.0 - r["distance"])) <= 1e-9
            direct = direct_cosine_similarity(query, [r["document"]])[0]
            assert abs(direct - r["similarity"]) <= 1e-4
        sims = [r["similarity"] for r in rows]
        assert sims == sorted(sims, reverse=True)

        unfiltered = dense_query("gift card validity", collection, top_k=3)
        assert len(unfiltered) == 3
        for r in unfiltered:
            assert 0.0 <= r["similarity"] <= 1.0
    finally:
        cleanup(store)


def check_report():
    text = REPORT_PATH.read_text(encoding="utf-8")
    assert text.count(TASK1_HEADING) == 1
    assert text.count(TASK2_HEADING) == 1
    assert text.index(TASK1_HEADING) < text.index(TASK2_HEADING)
    for marker in [
        "### Corpus preparation",
        "### Chunking evidence",
        "### Embeddings",
        "### ChromaDB persistent cosine collection",
        "### Metadata-filtered dense query",
    ]:
        assert marker in text


def main():
    docs = load_policy_corpus()
    check_corpus_preparation(docs)
    check_category_extraction()
    check_measured_lengths(docs)
    check_splitter(docs)
    embeddings = encode_corpus(docs)
    check_embeddings(embeddings)
    check_persist_reopen_and_rebuild(docs, embeddings)
    check_cosine_query(docs, embeddings)
    check_report()
    print("retrieval index checks passed")
    print(f"docs={len(docs)} shape={embeddings.shape} max_text=130 max_indexed=142")


if __name__ == "__main__":
    main()
