from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.retrieval import (
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBED_MODEL_NAME,
    build_and_persist_embeddings,
    build_collection,
    chunk_corpus,
    collection_uses_cosine,
    dense_query,
    direct_cosine_similarity,
    embedding_assertions,
    get_persistent_client,
    load_policy_corpus,
    measure_lengths,
    open_collection,
    verify_collection,
)

REPORT_PATH = ROOT / "reports" / "partD_support_assistant.md"
SUMMARY_PATH = ROOT / "experiments" / "partD_retrieval_summary.json"
TASK2_HEADING = "## Task 2 - Retrieval index"
QUERY = "What is the refund policy for a cancelled order?"
WHERE = {"category": "RF"}
TOP_K = 5


def run_build() -> dict:
    docs = load_policy_corpus()
    lengths = measure_lengths(docs)
    chunking = chunk_corpus(docs, chunk_size=300)
    emb, emb_meta = build_and_persist_embeddings(docs)
    checks = embedding_assertions(emb)

    build_info = build_collection(docs, emb, chroma_path=CHROMA_PATH, collection_name=COLLECTION_NAME, reset=True)
    collection = open_collection(chroma_path=CHROMA_PATH, collection_name=COLLECTION_NAME)
    verify = verify_collection(collection, docs)
    count_after_first = collection.count()

    # rebuild again explicitly to verify duplicate-free rebuild
    build_info2 = build_collection(docs, emb, chroma_path=CHROMA_PATH, collection_name=COLLECTION_NAME, reset=True)
    collection = open_collection(chroma_path=CHROMA_PATH, collection_name=COLLECTION_NAME)
    verify2 = verify_collection(collection, docs)
    count_after_second = collection.count()

    # reopen in a fresh client instance/process-equivalent object
    client2 = get_persistent_client(CHROMA_PATH)
    collection2 = client2.get_collection(COLLECTION_NAME)
    verify3 = verify_collection(collection2, docs)

    query_rows = dense_query(QUERY, collection2, top_k=TOP_K, where=WHERE)
    # verify filter
    for r in query_rows:
        if (r["metadata"] or {}).get("category") != WHERE["category"]:
            raise ValueError(f"metadata filter violated by {r['doc_id']}")

    # verify similarity conversion against direct cosine for returned docs
    for r in query_rows:
        direct = direct_cosine_similarity(QUERY, [r["document"]])
        expected_sim = float(direct[0])
        if abs(expected_sim - r["similarity"]) > 1e-4:
            raise ValueError(f"similarity mismatch for {r['doc_id']}: direct={expected_sim} chroma={r['similarity']}")
        r["direct_cosine_similarity"] = expected_sim

    summary = {
        "doc_count": len(docs),
        "lengths": lengths,
        "chunking": {
            "chunk_size": chunking["chunk_size"],
            "all_single_policy_text": chunking["all_single_policy_text"],
            "all_single_indexed": chunking["all_single_indexed"],
            "max_policy_chunks": chunking["max_policy_chunks"],
            "max_indexed_chunks": chunking["max_indexed_chunks"],
            "per_doc_policy_chunk_counts": {k: len(v) for k, v in chunking["policy_text_chunks"].items()},
            "per_doc_indexed_chunk_counts": {k: len(v) for k, v in chunking["indexed_text_chunks"].items()},
        },
        "embedding": emb_meta,
        "build": build_info,
        "verify": verify,
        "rebuild": {
            "count_after_first": int(count_after_first),
            "count_after_second": int(count_after_second),
            "verify_after_second": verify2,
            "no_duplicates": int(count_after_first) == int(count_after_second) == len(docs),
            "reopen_verify": verify3,
            "collection_metadata": getattr(collection2, "metadata", None),
        },
        "cosine": {
            "collection_uses_cosine": collection_uses_cosine(collection2),
            "collection_metadata": getattr(collection2, "metadata", None),
        },
        "query": {
            "query": QUERY,
            "where": WHERE,
            "top_k": TOP_K,
            "rows": query_rows,
            "all_satisfy_filter": all((r["metadata"] or {}).get("category") == WHERE["category"] for r in query_rows),
            "max_similarity_error_vs_direct": max(abs(r["similarity"] - r["direct_cosine_similarity"]) for r in query_rows),
        },
        "docs": [asdict(d) for d in docs],
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def render_task2(summary: dict) -> str:
    docs = summary["docs"]
    lengths = summary["lengths"]
    chunk = summary["chunking"]
    emb = summary["embedding"]
    q = summary["query"]
    lines = []
    lines.append(TASK2_HEADING)
    lines.append("")
    lines.append("### Corpus preparation")
    lines.append("")
    lines.append(f"- Loaded **{summary['doc_count']}** policy documents from `data/help_center.json`; all `doc_id` values unique and all policy texts nonempty.")
    lines.append("- Every document was indexed as the string `\"<doc_id>: <text>\"`.")
    lines.append("- Category metadata is the two letters immediately following `ZPOL-` in each `doc_id` (e.g., `ZPOL-RF-01` -> `RF`).")
    lines.append("")
    lines.append("| Representation | Maximum character length |")
    lines.append("| --- | ---: |")
    lines.append(f"| Original policy text alone | {lengths['max_policy_text_chars']} |")
    lines.append(f"| Indexed string `<doc_id>: <text>` | {lengths['max_indexed_text_chars']} |")
    lines.append("")
    lines.append("### Chunking evidence (recursive character splitter, chunk_size=300)")
    lines.append("")
    lines.append(f"- Policy-text chunks per document: all single chunks = **{chunk['all_single_policy_text']}** (max chunks in any document = {chunk['max_policy_chunks']}).")
    lines.append(f"- Indexed-string chunks per document: all single chunks = **{chunk['all_single_indexed']}** (max chunks in any document = {chunk['max_indexed_chunks']}).")
    lines.append("- Because every text and every indexed string is far shorter than 300 characters, one document is exactly one chunk. These policies are short, self-contained statements; splitting them would separate a rule from its conditions/exceptions and damage retrieval meaning, so no splitting is used.")
    lines.append("")
    lines.append("### Embeddings")
    lines.append("")
    lines.append(f"- Encoder: `{emb['model_name']}` on CPU, loaded lazily once per process; documents and queries use the same encoder with normalized embeddings.")
    lines.append(f"- Model revision: `{emb['model_revision']}`")
    lines.append(f"- Embedding shape: **{emb['shape']}**; all values finite: **{emb['finite']}**.")
    lines.append(f"- Maximum L2-norm error from 1.0: **{emb['max_norm_error']:.3e}** (absolute tolerance {emb['norm_tolerance']:.0e}, relative tolerance 0).")
    lines.append("")
    lines.append("### ChromaDB persistent cosine collection")
    lines.append("")
    lines.append(f"- Persisted local client under `chroma_store/` (gitignored); collection name `{COLLECTION_NAME}`.")
    lines.append(f"- Cosine distance configured explicitly via collection metadata `{{\"hnsw:space\": \"cosine\"}}` (Chroma default is squared Euclidean).")
    lines.append(f"- Precomputed normalized embeddings were supplied explicitly with `collection.add(embeddings=...)`, so Chroma cannot substitute a different encoder.")
    lines.append(f"- Collection count: **{summary['verify']['count']}**; stored ids/texts/category metadata match the corpus: ids={summary['verify']['ids_match']}, texts={summary['verify']['texts_match']}, metadata={summary['verify']['metadata_match']}.")
    lines.append(f"- Cosine space active: **{summary['cosine']['collection_uses_cosine']}**; collection metadata: `{summary['cosine']['collection_metadata']}`.")
    lines.append(f"- Rebuild check: first count={summary['rebuild']['count_after_first']}, second rebuild count={summary['rebuild']['count_after_second']}, duplicate-free={summary['rebuild']['no_duplicates']}. Reopened in a fresh persistent client and re-verified: count={summary['rebuild']['reopen_verify']['count']}.")
    lines.append("")
    lines.append("### Rebuild command")
    lines.append("")
    lines.append("```powershell")
    lines.append(r".\.venv\Scripts\python.exe scripts/partD_build_index.py")
    lines.append("```")
    lines.append("")
    lines.append("### Metadata-filtered dense query")
    lines.append("")
    lines.append(f"- Query: `{q['query']}`")
    lines.append(f"- Metadata filter: `{json.dumps(q['where'])}` (refund policies only)")
    lines.append(f"- Cosine distance -> similarity conversion: `similarity = 1 - distance`; verified against direct normalized-vector cosine for returned documents (max abs error `{q['max_similarity_error_vs_direct']:.3e}`).")
    lines.append(f"- All returned documents satisfy the metadata filter: **{q['all_satisfy_filter']}**.")
    lines.append("")
    lines.append("| Rank | doc_id | Distance | Similarity | Direct cosine | Category | Policy text |")
    lines.append("| ---: | --- | ---: | ---: | ---: | --- | --- |")
    for i, r in enumerate(q["rows"], start=1):
        text = r["document"].split(": ", 1)[1] if ": " in r["document"] else r["document"]
        lines.append(f"| {i} | {r['doc_id']} | {r['distance']:.6f} | {r['similarity']:.6f} | {r['direct_cosine_similarity']:.6f} | {r['metadata'].get('category')} | {text} |")
    lines.append("")
    return "\n".join(lines)


def upsert_task2(report_path: Path, section: str) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    text = report_path.read_text(encoding="utf-8")
    if TASK2_HEADING in text:
        start = text.index(TASK2_HEADING)
        rest = text[start + len(TASK2_HEADING):]
        m = None
        for marker in ["\n## Task 3"]:
            idx = rest.find(marker)
            if idx != -1 and (m is None or idx < m):
                m = idx
        if m is None:
            new = text[:start].rstrip() + "\n\n" + section.rstrip() + "\n"
        else:
            new = text[:start].rstrip() + "\n\n" + section.rstrip() + "\n\n" + rest[m:].lstrip("\n")
        report_path.write_text(new, encoding="utf-8")
    else:
        report_path.write_text(text.rstrip() + "\n\n" + section.rstrip() + "\n", encoding="utf-8")


def verify_report(report_path: Path, summary: dict) -> None:
    text = report_path.read_text(encoding="utf-8")
    required = [
        "## Task 1 - Prompt-engineered ticket triage",
        TASK2_HEADING,
        "### Corpus preparation",
        "### Chunking evidence",
        "### Embeddings",
        "### ChromaDB persistent cosine collection",
        "### Metadata-filtered dense query",
    ]
    for marker in required:
        if marker not in text:
            raise ValueError(f"report missing: {marker}")
    if text.count(required[0]) != 1 or text.count(required[1]) != 1:
        raise ValueError("task headings must appear exactly once")
    if text.index(required[0]) >= text.index(required[1]):
        raise ValueError("task headings out of order")
    if f"Collection count: **{summary['verify']['count']}**" not in text:
        raise ValueError("report missing collection count")
    for r in summary["query"]["rows"]:
        if r["doc_id"] not in text:
            raise ValueError(f"report missing query doc {r['doc_id']}")


def main() -> None:
    summary = run_build()
    section = render_task2(summary)
    upsert_task2(REPORT_PATH, section)
    verify_report(REPORT_PATH, summary)
    print(f"docs={summary['doc_count']} max_text={summary['lengths']['max_policy_text_chars']} max_indexed={summary['lengths']['max_indexed_text_chars']}")
    print(f"chunking all_single_policy={summary['chunking']['all_single_policy_text']} all_single_indexed={summary['chunking']['all_single_indexed']}")
    print(f"embedding_shape={summary['embedding']['shape']} max_norm_error={summary['embedding']['max_norm_error']:.3e}")
    print(f"model_revision={summary['embedding']['model_revision']}")
    print(f"collection_count={summary['verify']['count']} cosine={summary['cosine']['collection_uses_cosine']}")
    print(f"rebuild_no_duplicates={summary['rebuild']['no_duplicates']}")
    for r in summary["query"]["rows"]:
        print(f"query_doc={r['doc_id']} category={r['metadata'].get('category')} distance={r['distance']:.6f} similarity={r['similarity']:.6f} direct={r['direct_cosine_similarity']:.6f}")
    print("report_verification=PASSED")


if __name__ == "__main__":
    main()
