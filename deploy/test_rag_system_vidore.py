"""Retrieval quality of rag_system.py on one ViDoRe V3 subset, against notebook 10's numbers for the same queries.

    python deploy/test_rag_system_vidore.py                  # industrial
    python deploy/test_rag_system_vidore.py --subset hr
    python deploy/test_rag_system_vidore.py --gpu 1         # also start the model servers on GPU 1, and stop them after

Needs the embedder and reranker servers (`python deploy/rag_system.py servers start`, or --gpu here), the cached ViDoRe subset, and notebook 4's document headers
(for the titles). Each ViDoRe document is added as one document with its pages in order (add_document(pages=...)),
titled with the first line of its notebook 4 header, so the store looks like one built from the PDFs: one page is one
chunk, and a result's (document, page) maps back to a ViDoRe page. Pages without text are skipped, as rag_system.py
skips them. The store is kept in deploy/test_store_<subset>/ and reused when complete, so a rerun only searches.

Scores the English queries with nDCG@5 over pages, as notebooks 10 and 12 do, for the keyword search alone, the
vector search alone, and the full search, and compares them with
notebook 10's "separate, generic" columns in combined_runs.csv: the same models, instruction and pools on one
subset's index. rag_system.py differs from notebook 10 in two ways: SQLite FTS5's BM25 instead of bm25s, and a
"Title:" line on each page instead of the full generated header (title + one sentence about the document).
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from datasets import load_dataset  # noqa: E402

DEPLOY = Path(__file__).resolve().parent
sys.path.insert(0, str(DEPLOY))
import rag_system as rs  # noqa: E402
from rag_server import ROOT, header_cache  # noqa: E402

REFERENCE = {  # notebook 10, one index per subset, generic instruction
    "keyword search (BM25)": "nDCG@5 | separate, generic | BM25",
    "vector search": "nDCG@5 | separate, generic | dense",
    "full search (hybrid + rerank)": "nDCG@5 | separate, generic | hybrid + rerank",
}
HEADER_REFERENCE = "nDCG@5 | separate, generic | header hybrid + rerank"


def ndcg(ranked: list[str], rel: set[str], k: int = 5) -> float:
    dcg = sum(1 / math.log2(r + 1) for r, pid in enumerate(ranked[:k], 1) if pid in rel)
    return dcg / sum(1 / math.log2(r + 1) for r in range(1, min(len(rel), k) + 1))


def build_store(subset: str, path: Path) -> tuple[rs.RAGStore, dict[tuple[int, int], str]]:
    """The subset's documents, each with its pages. Returns the store and a map from (document id, page) to corpus_id."""
    corpus = load_dataset(f"vidore/vidore_v3_{subset}", "corpus")["test"].select_columns(
        ["corpus_id", "doc_id", "page_number_in_doc", "markdown"])
    headers = json.loads(header_cache(subset).read_text(encoding="utf-8"))
    titles = {d: (h.splitlines()[0].removeprefix("Title:").strip() if h else "") or d for d, h in headers.items()}
    docs = defaultdict(dict)  # ViDoRe doc_id -> {page index from 0: (corpus_id, text)}
    for c, d, p, m in zip(corpus["corpus_id"], corpus["doc_id"], corpus["page_number_in_doc"], corpus["markdown"]):
        docs[d][p] = (str(c), m or "")
    n_with_text = sum(bool(t.strip()) for pages in docs.values() for _, t in pages.values())

    done_file = path / "page_map.json"  # written last: its presence means the store is complete
    if done_file.exists():
        store = rs.RAGStore(path)
        page_map = {(d, p): c for d, p, c in json.loads(done_file.read_text())}
        report = store.check()
        if report["documents"] == len(docs) and report["chunks"] == n_with_text and report["chunks without a vector"] == 0:
            print(f"reusing {path}: {len(docs)} documents, {n_with_text} pages")
            return store, page_map
        store.close()
    shutil.rmtree(path, ignore_errors=True)
    store = rs.RAGStore(path)
    print(f"adding {len(docs)} documents, {len(corpus)} pages ({len(corpus) - n_with_text} without text, skipped)")
    page_map, t0 = {}, time.perf_counter()
    for n, (doc, pages) in enumerate(sorted(docs.items()), 1):
        texts = [pages.get(i, ("", ""))[1] for i in range(max(pages) + 1)]  # in page order; a gap stays a blank page
        added = store.add_document(pages=texts, title=titles.get(doc, doc))
        for i, (corpus_id, _) in pages.items():
            page_map[(added["id"], i + 1)] = corpus_id  # rag_system numbers pages from 1
        if n % 10 == 0:
            print(f"  {n}/{len(docs)} documents, {time.perf_counter() - t0:.0f} s")
    print(f"added in {time.perf_counter() - t0:.0f} s")
    done_file.write_text(json.dumps([[d, p, c] for (d, p), c in page_map.items()]))
    return store, page_map


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--subset", default="industrial")
    ap.add_argument("--gpu", help="start the model servers on this GPU if they are not running, and stop them at the end")
    a = ap.parse_args()
    subset = a.subset
    started = []
    if a.gpu is not None:
        started = [s for s, t in rs.start_servers(a.gpu).items() if t > 0]  # 0: it was already running
    try:
        run(subset)
    finally:
        for s in started:
            subprocess.run(["tmux", "kill-session", "-t", s], capture_output=True)
            print(f"{s}: stopped")


def run(subset: str) -> None:

    qrels = defaultdict(set)
    for row in load_dataset(f"vidore/vidore_v3_{subset}", "qrels")["test"]:
        if row["score"] > 0:
            qrels[row["query_id"]].add(str(row["corpus_id"]))
    queries = [q for q in load_dataset(f"vidore/vidore_v3_{subset}", "queries")["test"]
               if q["language"] == "english" and qrels.get(q["query_id"])]

    store, page_map = build_store(subset, DEPLOY / f"test_store_{subset}")
    print(f"store: {store.check()}")
    chunk_page = {r["id"]: page_map[(r["doc_id"], r["page"])]  # chunk id -> ViDoRe corpus_id
                  for r in store.db.execute("SELECT id, doc_id, page FROM chunks")}

    rows, t0 = [], time.perf_counter()
    for n, q in enumerate(queries, 1):
        rel = qrels[q["query_id"]]
        keyword = [chunk_page[c] for c in store._keyword_search(q["query"])]
        vector = [chunk_page[c] for c in store._vector_search(q["query"])]
        ts = time.perf_counter()
        hits = store.search(q["query"])  # the top 5 pages, as a user gets them
        search_ms = (time.perf_counter() - ts) * 1000
        full = [page_map[(h["doc_id"], h["page"])] for h in hits]
        rows.append({"query_id": q["query_id"], "keyword search (BM25)": ndcg(keyword, rel),
                     "vector search": ndcg(vector, rel), "full search (hybrid + rerank)": ndcg(full, rel),
                     "search ms": search_ms})
        if n % 50 == 0:
            print(f"  {n}/{len(queries)} queries, {time.perf_counter() - t0:.0f} s")
    store.close()
    runs = pd.DataFrame(rows)
    runs.to_csv(DEPLOY / f"test_runs_{subset}.csv", index=False)

    ref = pd.read_csv(ROOT / "combined_runs.csv")
    ref = ref[ref["subset"] == subset].merge(runs[["query_id"]], on="query_id")
    table = pd.DataFrame({"rag_system.py": runs[list(REFERENCE)].mean(),
                          "notebook 10": [ref[c].mean() for c in REFERENCE.values()]}, index=list(REFERENCE))
    table["difference (points)"] = 100 * (table["rag_system.py"] - table["notebook 10"])
    print(f"\nnDCG@5 on {subset}, {len(runs)} English queries ({len(ref)} matched in notebook 10)")
    print(table.round(3).to_string())
    print(f"notebook 10 with the full document headers (hybrid + rerank): {ref[HEADER_REFERENCE].mean():.3f}")
    print(f"search time: median {runs['search ms'].median():.0f} ms, p95 {runs['search ms'].quantile(0.95):.0f} ms")


if __name__ == "__main__":
    main()
