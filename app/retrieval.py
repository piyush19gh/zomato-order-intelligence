from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOCS_PATH = ROOT / "data" / "help_center.json"
CHROMA_PATH = ROOT / "chroma_store"
COLLECTION_NAME = "help_center_policies"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM_EXPECTED = 384
CHUNK_SIZE = 300
DOCS_EXPECTED = 18
NORM_TOL = 1e-6


@dataclass
class PolicyDoc:
    doc_id: str
    text: str
    indexed_text: str
    category: str


def load_policy_corpus(path: Path = DOCS_PATH) -> list[PolicyDoc]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    docs: list[PolicyDoc] = []
    seen = set()
    for item in raw:
        doc_id = str(item["doc_id"]).strip()
        text = str(item["text"])
        if not doc_id:
            raise ValueError("empty doc_id")
        if doc_id in seen:
            raise ValueError(f"duplicate doc_id: {doc_id}")
        seen.add(doc_id)
        if not text.strip():
            raise ValueError(f"empty policy text for {doc_id}")
        docs.append(PolicyDoc(doc_id=doc_id, text=text, indexed_text=build_indexed_text(doc_id, text), category=extract_category(doc_id)))
    if len(docs) != DOCS_EXPECTED:
        raise ValueError(f"expected {DOCS_EXPECTED} documents, got {len(docs)}")
    return docs


def build_indexed_text(doc_id: str, text: str) -> str:
    return f"{doc_id}: {text}"


def extract_category(doc_id: str) -> str:
    # format ZPOL-XX-nn; category is the two letters immediately following ZPOL-
    if not doc_id.startswith("ZPOL-"):
        raise ValueError(f"unexpected doc_id prefix: {doc_id}")
    rest = doc_id[len("ZPOL-"):]
    if len(rest) < 2:
        raise ValueError(f"doc_id too short to contain a category: {doc_id}")
    cat = rest[:2]
    if not cat.isalpha():
        raise ValueError(f"category prefix is not alphabetic in doc_id: {doc_id}")
    return cat


def measure_lengths(docs: list[PolicyDoc]) -> dict[str, int]:
    return {
        "max_policy_text_chars": max(len(d.text) for d in docs),
        "max_indexed_text_chars": max(len(d.indexed_text) for d in docs),
    }


def recursive_character_split(text: str, chunk_size: int = CHUNK_SIZE, separators: list[str] | None = None) -> list[str]:
    """Small reusable recursive character splitter (same semantics needed for the assignment check)."""
    if len(text) <= chunk_size:
        return [text]
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]
    # find first separator that appears
    sep = None
    for s in separators:
        if s == "" or s in text:
            sep = s
            break
    if sep is None or sep == "":
        # hard split
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    parts = text.split(sep)
    # greedy merge small parts back together
    chunks: list[str] = []
    current = ""
    for part in parts:
        candidate = (current + sep + part) if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(part) > chunk_size:
                chunks.extend(recursive_character_split(part, chunk_size, separators))
                current = ""
            else:
                current = part
    if current:
        chunks.append(current)
    return chunks


def chunk_corpus(docs: list[PolicyDoc], chunk_size: int = CHUNK_SIZE) -> dict[str, Any]:
    per_doc_text = {d.doc_id: recursive_character_split(d.text, chunk_size) for d in docs}
    per_doc_indexed = {d.doc_id: recursive_character_split(d.indexed_text, chunk_size) for d in docs}
    return {
        "chunk_size": chunk_size,
        "policy_text_chunks": per_doc_text,
        "indexed_text_chunks": per_doc_indexed,
        "all_single_policy_text": all(len(v) == 1 for v in per_doc_text.values()),
        "all_single_indexed": all(len(v) == 1 for v in per_doc_indexed.values()),
        "max_policy_chunks": max(len(v) for v in per_doc_text.values()),
        "max_indexed_chunks": max(len(v) for v in per_doc_indexed.values()),
    }


_MODEL = None
_MODEL_LOCK = threading.Lock()


def get_encoder(model_name: str = EMBED_MODEL_NAME):
    global _MODEL
    if _MODEL is not None and getattr(_MODEL, "model_name", model_name) == model_name:
        return _MODEL
    with _MODEL_LOCK:
        if _MODEL is not None and getattr(_MODEL, "model_name", model_name) == model_name:
            return _MODEL
        # conservative CPU thread setting for local inference
        try:
            import torch
            torch.set_num_threads(max(1, int(os.environ.get("RETRIEVAL_CPU_THREADS", "4"))))
        except Exception:
            pass
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name, device="cpu")
        model.model_name = model_name
        _MODEL = model
    return _MODEL


def model_revision(model_name: str = EMBED_MODEL_NAME) -> str | None:
    try:
        from huggingface_hub import model_info
        info = model_info(model_name)
        return getattr(info, "sha", None)
    except Exception:
        return None


def encode_texts(
    texts: list[str],
    model_name: str = EMBED_MODEL_NAME,
    normalize: bool = True,
    batch_size: int = 16,
    show_progress_bar: bool = False,
) -> np.ndarray:
    model = get_encoder(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=normalize,
        convert_to_numpy=True,
        show_progress_bar=show_progress_bar,
    )
    arr = np.asarray(embeddings, dtype=np.float64)
    return arr


def encode_corpus(docs: list[PolicyDoc], model_name: str = EMBED_MODEL_NAME) -> np.ndarray:
    return encode_texts([d.indexed_text for d in docs], model_name=model_name, normalize=True)


def embedding_assertions(embeddings: np.ndarray) -> dict[str, Any]:
    emb = np.asarray(embeddings, dtype=np.float64)
    if emb.ndim != 2:
        raise ValueError(f"embeddings must be 2-D, got shape {emb.shape}")
    shape = tuple(int(x) for x in emb.shape)
    if shape != (DOCS_EXPECTED, EMBED_DIM_EXPECTED):
        raise ValueError(f"expected embedding shape {(DOCS_EXPECTED, EMBED_DIM_EXPECTED)}, got {shape}")
    if not np.isfinite(emb).all():
        raise ValueError("embeddings contain non-finite values")
    norms = np.linalg.norm(emb, axis=1)
    max_norm_error = float(np.max(np.abs(norms - 1.0))) if norms.size else 0.0
    if max_norm_error > NORM_TOL:
        raise ValueError(f"embedding norm error {max_norm_error} exceeds tolerance {NORM_TOL}")
    return {
        "shape": shape,
        "finite": True,
        "max_norm_error": max_norm_error,
        "norm_tolerance": NORM_TOL,
    }


def get_persistent_client(chroma_path: Path = CHROMA_PATH):
    import chromadb
    chroma_path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(chroma_path))


def get_or_create_collection(client, collection_name: str = COLLECTION_NAME):
    # explicitly request cosine space (Chroma default is squared L2)
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def build_collection(
    docs: list[PolicyDoc],
    embeddings: np.ndarray,
    chroma_path: Path = CHROMA_PATH,
    collection_name: str = COLLECTION_NAME,
    reset: bool = True,
) -> dict[str, Any]:
    client = get_persistent_client(chroma_path)
    # only delete the target collection; never touch unrelated collections
    if reset:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    ids = [d.doc_id for d in docs]
    documents = [d.indexed_text for d in docs]
    metadatas = [{"category": d.category} for d in docs]
    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
    )
    return {
        "collection_name": collection_name,
        "count": collection.count(),
        "path": str(chroma_path),
    }


def open_collection(chroma_path: Path = CHROMA_PATH, collection_name: str = COLLECTION_NAME):
    client = get_persistent_client(chroma_path)
    return client.get_collection(collection_name)


def collection_uses_cosine(collection) -> bool:
    md = getattr(collection, "metadata", None) or {}
    space = str(md.get("hnsw:space", "")).lower()
    return space == "cosine"


def verify_collection(collection, docs: list[PolicyDoc]) -> dict[str, Any]:
    count = int(collection.count())
    expected = {d.doc_id: d for d in docs}
    got = collection.get(ids=list(expected.keys()))
    ids = list(got.get("ids", []))
    documents = list(got.get("documents", []))
    metadatas = list(got.get("metadatas", []))
    if count != DOCS_EXPECTED:
        raise ValueError(f"collection count {count} != {DOCS_EXPECTED}")
    if set(ids) != set(expected):
        raise ValueError("stored document ids do not match corpus")
    for doc_id, doc_text, md in zip(ids, documents, metadatas):
        d = expected[doc_id]
        if doc_text != d.indexed_text:
            raise ValueError(f"stored text mismatch for {doc_id}")
        if (md or {}).get("category") != d.category:
            raise ValueError(f"stored category mismatch for {doc_id}")
    return {
        "count": count,
        "ids_match": True,
        "texts_match": True,
        "metadata_match": True,
        "uses_cosine": collection_uses_cosine(collection),
        "collection_metadata": getattr(collection, "metadata", None),
    }


def dense_query(
    query: str,
    collection,
    top_k: int = 5,
    where: dict | None = None,
    model_name: str = EMBED_MODEL_NAME,
) -> list[dict[str, Any]]:
    q = encode_texts([query], model_name=model_name, normalize=True)
    qv = q[0].tolist()
    result = collection.query(
        query_embeddings=[qv],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    ids = result["ids"][0]
    docs = result["documents"][0]
    metas = result["metadatas"][0]
    dists = result["distances"][0]
    rows = []
    for doc_id, doc, md, dist in zip(ids, docs, metas, dists):
        rows.append({
            "doc_id": doc_id,
            "document": doc,
            "metadata": md,
            "distance": float(dist),
            "similarity": float(1.0 - float(dist)),
        })
    return rows


def direct_cosine_similarity(query: str, documents: list[str], model_name: str = EMBED_MODEL_NAME) -> np.ndarray:
    q = encode_texts([query], model_name=model_name, normalize=True)
    d = encode_texts(documents, model_name=model_name, normalize=True)
    sims = d @ q[0]
    return np.asarray(sims, dtype=np.float64)


def embedding_cache_path(model_name: str = EMBED_MODEL_NAME) -> Path:
    return ROOT / "experiments" / ("partD_retrieval_embeddings_" + hashlib.sha256(model_name.encode()).hexdigest()[:12] + ".npz")


def build_and_persist_embeddings(docs: list[PolicyDoc], model_name: str = EMBED_MODEL_NAME) -> tuple[np.ndarray, dict[str, Any]]:
    revision = model_revision(model_name)
    emb = encode_corpus(docs, model_name=model_name)
    checks = embedding_assertions(emb)
    cache = embedding_cache_path(model_name)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache,
        embeddings=emb,
        doc_ids=np.array([d.doc_id for d in docs]),
        texts=np.array([d.indexed_text for d in docs]),
        model_name=np.array([model_name]),
        revision=np.array([str(revision)]),
    )
    return emb, {"model_revision": revision, "model_name": model_name, **checks, "cache_path": str(cache)}


# ---------------------------------------------------------------------------
# Part D Task 3: retrieval strategies (dense, BM25, hybrid RRF, cross-encoder)
# ---------------------------------------------------------------------------

import re

RETRIEVE_TOP_K = 10
RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase and split on anything other than letters and digits.

    This turns ZPOL-GC-04 into ["zpol", "gc", "04"] so quoted policy ids match.
    """
    return TOKEN_RE.findall(text.lower())


def build_bm25_index(docs: list["PolicyDoc"]):
    from rank_bm25 import BM25Okapi

    tokenized = [tokenize(d.indexed_text) for d in docs]
    return BM25Okapi(tokenized, k1=BM25_K1, b=BM25_B)


def _deterministic_sort(rows: list[dict[str, Any]], score_key: str, descending: bool = True) -> list[dict[str, Any]]:
    if descending:
        return sorted(rows, key=lambda r: (-float(r[score_key]), r["doc_id"]))
    return sorted(rows, key=lambda r: (float(r[score_key]), r["doc_id"]))


def dense_search(query: str, collection, top_k: int = RETRIEVE_TOP_K, model_name: str = EMBED_MODEL_NAME) -> list[dict[str, Any]]:
    """Dense cosine retrieval over the Chroma collection (unit-length vectors)."""
    rows = dense_query(query, collection, top_k=top_k, model_name=model_name)
    for row in rows:
        row["dense_rank"] = None
    rows = _deterministic_sort(rows, "similarity", descending=True)
    for idx, row in enumerate(rows, start=1):
        row["dense_rank"] = idx
    return rows


def bm25_search(query: str, bm25, docs: list["PolicyDoc"], top_k: int = RETRIEVE_TOP_K) -> list[dict[str, Any]]:
    """BM25 retrieval returning only strictly positive scores, deterministic tie-break by doc_id."""
    scores = bm25.get_scores(tokenize(query))
    rows = []
    for doc, score in zip(docs, scores):
        s = float(score)
        if s > 0.0:
            rows.append({
                "doc_id": doc.doc_id,
                "document": doc.indexed_text,
                "metadata": {"category": doc.category},
                "bm25_score": s,
            })
    rows = _deterministic_sort(rows, "bm25_score", descending=True)
    rows = rows[:top_k]
    for idx, row in enumerate(rows, start=1):
        row["bm25_rank"] = idx
    return rows


def reciprocal_rank_fusion(
    dense_rows: list[dict[str, Any]],
    bm25_rows: list[dict[str, Any]],
    k: int = RRF_K,
    top_k: int = RETRIEVE_TOP_K,
) -> list[dict[str, Any]]:
    """Reciprocal rank fusion of two ranked lists using one-based ranks.

    Each document contributes 1/(k+rank) from every retriever that contains it;
    absent documents contribute zero. Documents are deduplicated by doc_id and
    ordered by fused score descending with a deterministic doc_id tie-break.
    """
    by_id: dict[str, dict[str, Any]] = {}

    for rank, row in enumerate(dense_rows, start=1):
        doc_id = row["doc_id"]
        entry = by_id.setdefault(doc_id, {
            "doc_id": doc_id,
            "document": row.get("document"),
            "metadata": row.get("metadata"),
            "dense_rank": None,
            "bm25_rank": None,
            "dense_similarity": None,
            "bm25_score": None,
            "rrf_score": 0.0,
        })
        entry["dense_rank"] = rank
        entry["dense_similarity"] = float(row.get("similarity")) if row.get("similarity") is not None else None
        entry["rrf_score"] += 1.0 / (k + rank)

    for rank, row in enumerate(bm25_rows, start=1):
        doc_id = row["doc_id"]
        entry = by_id.setdefault(doc_id, {
            "doc_id": doc_id,
            "document": row.get("document"),
            "metadata": row.get("metadata"),
            "dense_rank": None,
            "bm25_rank": None,
            "dense_similarity": None,
            "bm25_score": None,
            "rrf_score": 0.0,
        })
        entry["bm25_rank"] = rank
        entry["bm25_score"] = float(row.get("bm25_score")) if row.get("bm25_score") is not None else None
        entry["rrf_score"] += 1.0 / (k + rank)

    fused = list(by_id.values())
    fused = _deterministic_sort(fused, "rrf_score", descending=True)
    fused = fused[:top_k]
    for idx, row in enumerate(fused, start=1):
        row["hybrid_rank"] = idx
    return fused


_CROSS_ENCODER = None
_CROSS_ENCODER_LOCK = threading.Lock()


def cross_encoder_revision(model_name: str = CROSS_ENCODER_MODEL) -> str | None:
    return model_revision(model_name)


def get_cross_encoder(model_name: str = CROSS_ENCODER_MODEL):
    global _CROSS_ENCODER
    if _CROSS_ENCODER is not None and getattr(_CROSS_ENCODER, "model_name", model_name) == model_name:
        return _CROSS_ENCODER
    with _CROSS_ENCODER_LOCK:
        if _CROSS_ENCODER is not None and getattr(_CROSS_ENCODER, "model_name", model_name) == model_name:
            return _CROSS_ENCODER
        try:
            import torch
            torch.set_num_threads(max(1, int(os.environ.get("RETRIEVAL_CPU_THREADS", "4"))))
        except Exception:
            pass
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(model_name, device="cpu")
        model.model_name = model_name
        _CROSS_ENCODER = model
    return _CROSS_ENCODER


def rerank_with_cross_encoder(
    query: str,
    candidates: list[dict[str, Any]],
    model_name: str = CROSS_ENCODER_MODEL,
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    """Reorder the given candidates by cross-encoder relevance; membership is preserved.

    The returned list always contains every input candidate exactly once.
    """
    if not candidates:
        return []
    model = get_cross_encoder(model_name)
    pairs = [(query, c["document"]) for c in candidates]
    scores = model.predict(pairs, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False)
    rows = []
    for candidate, score in zip(candidates, scores):
        row = dict(candidate)
        row["cross_encoder_score"] = float(score)
        rows.append(row)
    rows = _deterministic_sort(rows, "cross_encoder_score", descending=True)
    for idx, row in enumerate(rows, start=1):
        row["rerank_rank"] = idx
    return rows
