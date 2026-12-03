"""RAG MCP server for the five English ViDoRe V3 collections (written by 12_RAG_Deployment_Test.ipynb).

Pipeline (notebooks 8-11, one combined index as in notebook 10):
  BM25 + Qwen3-Embedding-4B over "document header + page", RRF of the two top-50 lists,
  Qwen3-Reranker-4B on the top 20 (reads the plain page), top 5 returned.
  ask() also answers with Qwen3.5-9B from the top 5 pages, as in notebook 11.
The three models run in separate vLLM servers; this process holds the indexes and calls them over HTTP.

Run:  python rag_server.py            (serves MCP over streamable HTTP at http://127.0.0.1:8000/mcp)
Import: the notebook imports this module for component checks; nothing loads until get_index() is called.
"""
import asyncio
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import bm25s
import httpx
import numpy as np
import Stemmer

ROOT = Path(os.environ.get("RAG_ROOT", Path(__file__).resolve().parent.parent))  # the folder of the notebooks and caches
SUBSETS = ["industrial", "computer_science", "pharmaceuticals", "finance_en", "hr"]
EMBED_URL = os.environ.get("EMBED_URL", "http://127.0.0.1:8001")
RERANK_URL = os.environ.get("RERANK_URL", "http://127.0.0.1:8002")
GEN_URL = os.environ.get("GEN_URL", "http://127.0.0.1:8003")
MCP_PORT = int(os.environ.get("MCP_PORT", "8000"))

EMBED_MODEL, MAX_SEQ_LENGTH = "Qwen/Qwen3-Embedding-4B", 2048
RERANK_MODEL, RERANK_MAX_LEN = "Qwen/Qwen3-Reranker-4B", 2048
GEN_MODEL = "Qwen/Qwen3.5-9B"
LLM_HEADER_MODEL = "Qwen/Qwen3-1.7B"  # wrote the cached document headers
RRF_POOL, RRF_C, RERANK_POOL, TOP_K = 50, 60, 20, 5

# One generic instruction for every query (notebook 10)
GENERIC_QUERY_PROMPT = "Instruct: Given a question, retrieve the document page that answers it\nQuery:"
GENERIC_RERANK_INSTRUCTION = "Given a question, judge whether the document page answers it"
RERANK_PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct '
                 'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

# Answering (notebook 11)
PAGE_CHARS, GEN_MAX_NEW_TOKENS = 6000, 300
NOT_FOUND = "NOT FOUND"
ANSWER_SYSTEM = ("You answer questions about documents using only the pages provided. "
                 "Answer concisely but completely, in at most five sentences. Give numbers, names and lists exactly as the pages state them. "
                 f"If the pages do not contain the answer, reply exactly: {NOT_FOUND}")


# ---------------------------------------------------------------- index (loaded once, on first use)
class Index:
    def __init__(self):
        from datasets import load_dataset
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer  # tokenizers alone: transformers would also import torch (about 0.9 GB of RAM)

        t0 = time.perf_counter()
        self.subset, self.corpus_id, self.doc_id, self.texts, self.header_texts = [], [], [], [], []
        self.titles = {}  # (subset, doc_id) -> title
        vectors = []
        for subset in SUBSETS:
            corpus = load_dataset(f"vidore/vidore_v3_{subset}", "corpus")["test"].select_columns(["corpus_id", "doc_id", "markdown"])
            headers = json.loads(header_cache(subset).read_text(encoding="utf-8"))
            texts = [t or "" for t in corpus["markdown"]]
            htexts = [f"{headers[d]}\n\n{t}" for d, t in zip(corpus["doc_id"], texts)]
            path = ROOT / (f"text_embeddings/page_emb_{EMBED_MODEL.split('/')[-1]}_{MAX_SEQ_LENGTH}_document-header_augmentation_"
                           f"{text_hash(htexts)}_{subset}.npy")
            vectors.append(np.load(path).astype(np.float32))
            self.subset += [subset] * len(texts)
            self.corpus_id += [str(c) for c in corpus["corpus_id"]]
            self.doc_id += list(corpus["doc_id"])
            self.texts += texts
            self.header_texts += htexts
            for d, h in headers.items():
                first = h.splitlines()[0].removeprefix("Title:").strip() if h else ""
                self.titles[(subset, d)] = first or d
        self.vectors = np.concatenate(vectors)  # unit vectors, one row per page
        self.position = {f"{s}/{c}": i for i, (s, c) in enumerate(zip(self.subset, self.corpus_id))}
        self.stemmer = Stemmer.Stemmer("english")
        self.bm25 = bm25s.BM25()
        self.bm25.index(bm25s.tokenize(self.header_texts, stopwords="en", stemmer=self.stemmer, show_progress=False),
                        show_progress=False)
        self.rr_tok = Tokenizer.from_file(hf_hub_download(RERANK_MODEL, "tokenizer.json"))  # same ids as AutoTokenizer
        self.load_seconds = time.perf_counter() - t0

    def page_id(self, i: int) -> str:
        return f"{self.subset[i]}/{self.corpus_id[i]}"

    def title(self, i: int) -> str:
        return self.titles.get((self.subset[i], self.doc_id[i]), self.doc_id[i])


def header_cache(subset: str) -> Path:
    header_system = ("You read the first pages of a document and identify it. Answer in exactly two lines:\n"
                     "Title: <the document's title, including any manual or report number>\n"
                     "About: <one sentence on what the document covers>")
    h = hashlib.md5(repr((LLM_HEADER_MODEL, header_system, 2500, 96)).encode()).hexdigest()[:8]
    return ROOT / f"generated_text/doc_headers_{LLM_HEADER_MODEL.split('/')[-1]}_{h}_{subset}.json"


def text_hash(texts: list[str]) -> str:
    return hashlib.md5("\x00".join(texts).encode()).hexdigest()[:8]


_index: Index | None = None
_client: httpx.AsyncClient | None = None


def get_index() -> Index:
    global _index
    if _index is None:
        _index = Index()
    return _index


def client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=120, limits=httpx.Limits(max_connections=64))
    return _client


# ---------------------------------------------------------------- pipeline stages
def top_ids(scores: np.ndarray, k: int) -> list[int]:
    idx = np.argpartition(-scores, k)[:k]
    return idx[np.argsort(-scores[idx])].tolist()


def rrf(rankings: list[list[int]], c: int = RRF_C) -> list[int]:
    fused = defaultdict(float)
    for ranked in rankings:
        for rank, i in enumerate(ranked, 1):
            fused[i] += 1 / (c + rank)
    return sorted(fused, key=fused.get, reverse=True)


async def embed_query(question: str) -> np.ndarray:
    r = await client().post(f"{EMBED_URL}/v1/embeddings", json={"model": EMBED_MODEL, "input": [GENERIC_QUERY_PROMPT + question]})
    r.raise_for_status()
    v = np.asarray(r.json()["data"][0]["embedding"], dtype=np.float32)
    return v / np.linalg.norm(v)


def rerank_documents(question: str, positions: list[int]) -> tuple[str, list[str]]:
    # The same token sequence as notebooks 8-11: prefix + "<Instruct>... <Query>... <Document>: page" (cut to fit 2,048 tokens) + suffix.
    # vLLM scores (query, document) as one concatenated sequence, so the prefix goes into the query and the suffix into each document.
    ix = get_index()
    tok = ix.rr_tok
    head = f"<Instruct>: {GENERIC_RERANK_INSTRUCTION}\n<Query>: {question}\n<Document>: "
    n_tokens = lambda s: len(tok.encode(s, add_special_tokens=False).ids)
    room = RERANK_MAX_LEN - n_tokens(RERANK_PREFIX) - n_tokens(RERANK_SUFFIX) - n_tokens(head)
    docs = []
    for i in positions:
        ids = tok.encode(ix.texts[i], add_special_tokens=False).ids
        page = ix.texts[i] if len(ids) <= room else tok.decode(ids[:max(room, 0)], skip_special_tokens=False)
        docs.append(page + RERANK_SUFFIX)
    return RERANK_PREFIX + head.removesuffix("<Document>: "), ["<Document>: " + d for d in docs]


async def rerank(question: str, positions: list[int]) -> list[float]:
    query, documents = rerank_documents(question, positions)
    r = await client().post(f"{RERANK_URL}/rerank", json={"model": RERANK_MODEL, "query": query, "documents": documents})
    r.raise_for_status()
    scores = [0.0] * len(positions)
    for item in r.json()["results"]:
        scores[item["index"]] = item["relevance_score"]
    return scores


async def search_pages(question: str, top_k: int = TOP_K) -> tuple[list[int], list[float], dict[str, float]]:
    ix = get_index()
    t = {}
    t0 = time.perf_counter()
    tokens = bm25s.tokenize(question, stopwords="en", stemmer=ix.stemmer, return_ids=False, show_progress=False)[0]
    bm = top_ids(ix.bm25.get_scores(tokens), RRF_POOL)
    t1 = time.perf_counter(); t["bm25"] = t1 - t0
    q = await embed_query(question)
    de = await asyncio.to_thread(lambda: top_ids(ix.vectors @ q, RRF_POOL))
    t2 = time.perf_counter(); t["dense"] = t2 - t1
    candidates = rrf([bm, de])[:RERANK_POOL]
    t3 = time.perf_counter(); t["rrf"] = t3 - t2
    scores = await rerank(question, candidates)
    order = np.argsort(-np.array(scores), kind="stable")[:top_k]
    t4 = time.perf_counter(); t["rerank"] = t4 - t3
    return [candidates[i] for i in order], [scores[i] for i in order], {k: round(v * 1000, 1) for k, v in t.items()}


def answer_messages(question: str, positions: list[int]) -> list[dict]:
    ix = get_index()
    blocks = [f"[Page {k}] {ix.title(i)}\n{ix.texts[i][:PAGE_CHARS].strip() or '(no text on this page)'}"
              for k, i in enumerate(positions, 1)]
    return [{"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": "\n\n".join(blocks) + f"\n\nQuestion: {question}"}]


async def generate(messages: list[dict], max_tokens: int = GEN_MAX_NEW_TOKENS) -> tuple[str, dict]:
    r = await client().post(f"{GEN_URL}/v1/chat/completions", json={
        "model": GEN_MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False}})
    r.raise_for_status()
    body = r.json()
    return body["choices"][0]["message"]["content"].strip(), body.get("usage", {})


def page_record(i: int, score: float | None = None, chars: int | None = None) -> dict:
    ix = get_index()
    text = ix.texts[i] if chars is None else ix.texts[i][:chars]
    rec = {"page_id": ix.page_id(i), "collection": ix.subset[i], "document": ix.title(i), "text": text}
    if score is not None:
        rec["score"] = round(score, 4)
    return rec


# MCP tools
def build_server():
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError  # its message reaches the client

    mcp = MCPServer("vidore-rag", instructions=(
        "Search and question answering over five English document collections (ViDoRe V3): industrial technical manuals, "
        "a computer science textbook, pharmaceutical regulatory reports, banks' 2024 annual reports, and European "
        "employment and labour market reports. Use search to find pages, ask for a generated answer with sources."))

    @mcp.tool()
    async def search(question: str, top_k: int = TOP_K, page_chars: int = 1500) -> dict[str, Any]:
        """Find the pages that best answer a question. Returns up to top_k pages (most relevant first) with
        their collection, document title, reranker score (0-1) and the first page_chars characters of the page text."""
        top_k = max(1, min(top_k, RERANK_POOL))
        positions, scores, timings = await search_pages(question, top_k)
        return {"results": [page_record(i, s, page_chars) for i, s in zip(positions, scores)], "timings_ms": timings}

    @mcp.tool()
    async def ask(question: str) -> dict[str, Any]:
        """Answer a question from the 5 best pages. The answer cites pages as [Page k], where k is the position in
        sources. If the pages do not contain the answer, the answer is NOT FOUND."""
        t0 = time.perf_counter()
        positions, scores, timings = await search_pages(question, TOP_K)
        t1 = time.perf_counter()
        answer, usage = await generate(answer_messages(question, positions))
        timings["generate"] = round((time.perf_counter() - t1) * 1000, 1)
        timings["total"] = round((time.perf_counter() - t0) * 1000, 1)
        return {"answer": answer, "sources": [page_record(i, s, 0) | {"page": k} for k, (i, s) in enumerate(zip(positions, scores), 1)],
                "usage": usage, "timings_ms": timings}

    @mcp.tool()
    async def get_page(page_id: str) -> dict[str, Any]:
        """Full text of one page, by the page_id that search or ask returned (for example "hr/123")."""
        ix = get_index()
        if page_id not in ix.position:
            raise ToolError(f"unknown page_id {page_id!r}; use a page_id returned by search or ask")
        return page_record(ix.position[page_id])

    @mcp.tool()
    async def list_collections() -> dict[str, Any]:
        """The collections in the index, with their documents and page counts."""
        ix = get_index()
        out = defaultdict(lambda: defaultdict(int))
        for i in range(len(ix.texts)):
            out[ix.subset[i]][ix.title(i)] += 1
        return {s: {"pages": sum(d.values()), "documents": dict(d)} for s, d in out.items()}

    return mcp


if __name__ == "__main__":
    ix = get_index()
    print(f"index ready: {len(ix.texts)} pages in {ix.load_seconds:.0f} s", flush=True)
    build_server().run(transport="streamable-http", host="127.0.0.1", port=MCP_PORT, stateless_http=True, json_response=True)
