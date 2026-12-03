"""RAG document store: add, read, update and delete documents, and retrieve passages for a question.

Storage, in one folder (default deploy/store/, or $RAG_STORE):

  rag.sqlite   the source of truth: documents, their chunks, and an FTS5 full-text index of the chunks (keyword search, BM25)
  chroma/      Chroma vector database: one vector per chunk, under the chunk's id; the collection also records the
               embedding model, and a store opened with another model is refused

Models: the pipeline of notebooks 8-12, served by notebook 12's vLLM servers (this process itself uses no GPU):
  Qwen3-Embedding-4B   (:8001)  vectors of "title + chunk"; questions get notebook 10's generic instruction
  Qwen3-Reranker-4B    (:8002)  scores the top 20 candidates, P("yes") between 0 and 1
Their settings and prompts are imported from rag_server.py, so both servers stay the same pipeline.

Retrieval: keyword top 50 (SQLite FTS5, BM25) and vector top 50 (Chroma, cosine), fused with reciprocal rank fusion
(RRF), the top 20 reranked, top k returned. There is no answer generation: the result is the passages (with document
title and page) that an LLM, or a person, would read.

One page is one chunk: a PDF page, one entry of `pages`, or a whole text file. Pages are never split, as in the
notebooks: the embedder and the reranker read the first 2,048 tokens of a long page, while SQLite keeps the whole page
for keyword search and for the results. Pages with no text are skipped, but the others keep their page numbers.

Command line (the model servers first: `servers start` runs them in tmux, as notebook 12 does, and leaves them running):
  python rag_system.py servers start [--gpu 1]                  embedder and reranker on vLLM; skips any already running
  python rag_system.py servers status
  python rag_system.py servers stop
  python rag_system.py add FILE [--title T]                    .pdf, .txt or .md
  python rag_system.py list
  python rag_system.py show DOC_ID [--chunks]
  python rag_system.py update DOC_ID [--file FILE] [--title T]
  python rag_system.py delete DOC_ID
  python rag_system.py search "question" [--top-k 5]
  python rag_system.py check [--repair]

From Python:
  from rag_system import RAGStore
  store = RAGStore()
  doc = store.add_document("manual.pdf")
  doc = store.add_document(pages=["page 1 text", "page 2 text"], title="Pump manual")  # text already extracted
  hits = store.search("What is the maximum pressure?")
"""
import argparse
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag_server import (EMBED_MODEL, EMBED_URL, GENERIC_QUERY_PROMPT, GENERIC_RERANK_INSTRUCTION, MAX_SEQ_LENGTH,
                        RERANK_MAX_LEN, RERANK_MODEL, RERANK_POOL, RERANK_PREFIX, RERANK_SUFFIX, RERANK_URL, RRF_C,
                        RRF_POOL, TOP_K)

STORE = Path(os.environ.get("RAG_STORE", Path(__file__).resolve().parent / "store"))
EMBED_BATCH = 32

# The model servers: notebook 12's embedder and reranker settings. vLLM lives in its own venv (it pins its own torch).
VLLM = Path(os.environ.get("VLLM_VENV", Path.home() / ".venv-vllm")) / "bin" / "vllm"
LOGS = Path(__file__).resolve().parent / "logs"
GPU_MEMORY = "0.14"  # share of the GPU's memory per server: about 11 GB of an 80 GB H100 (4B weights + working room)
RERANK_OVERRIDES = {"architectures": ["Qwen3ForSequenceClassification"], "classifier_from_token": ["no", "yes"],
                    "is_original_qwen3_reranker": True}  # turns the yes/no language model head into a classifier: P("yes")
PASS_ENV = ["CUDA_VISIBLE_DEVICES", "HF_HOME", "HF_HUB_CACHE", "HF_HUB_OFFLINE", "HF_TOKEN", "VLLM_LOGGING_LEVEL"]
SERVERS = {  # tmux session -> (url, model, vllm serve arguments)
    "rag-embed": (EMBED_URL, EMBED_MODEL,
                  ["--runner", "pooling", "--dtype", "float16", "--max-model-len", str(MAX_SEQ_LENGTH),
                   "--gpu-memory-utilization", GPU_MEMORY]),
    "rag-rerank": (RERANK_URL, RERANK_MODEL,
                   ["--runner", "pooling", "--dtype", "float16", "--max-model-len", str(RERANK_MAX_LEN),
                    "--gpu-memory-utilization", GPU_MEMORY, "--hf-overrides", json.dumps(RERANK_OVERRIDES)]),
}
FILE_TYPES = {".pdf", ".txt", ".md"}
STOPWORDS = set("""a about above after again against all am an and any are as at be because been before being below between
both but by can could did do does doing down during each few for from further had has have having he her here hers him his
how i if in into is it its itself just me more most my no nor not of off on once only or other our ours out over own same
she should so some such than that the their theirs them then there these they this those through to too under until up very
was we were what when where which while who whom why will with would you your yours""".split())  # left out of keyword search

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,  -- 1, 2, 3...; never reused after a delete
    title    TEXT NOT NULL,
    n_pages  INTEGER NOT NULL,
    n_chunks INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id     TEXT PRIMARY KEY,               -- "<doc_id>-<seq>", also the Chroma id
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    seq    INTEGER NOT NULL,
    page   INTEGER NOT NULL,               -- page number, from 1 (a text file is page 1); one chunk per page
    text   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_by_doc ON chunks(doc_id);
-- keyword index; its rowid is the chunk's row-id. Porter stemming: "pressures" matches "pressure".
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(title, text, tokenize='porter unicode61');
"""


# --- reading ---
def read_pages(path: Path) -> list[str]:
    """The text of each page of a PDF (no OCR: a scanned PDF has none), or the whole of a text file as one page."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        import pymupdf

        with pymupdf.open(path) as pdf:
            return [page.get_text(sort=True) for page in pdf]
    if ext in (".txt", ".md"):
        return [path.read_text(encoding="utf-8", errors="replace")]
    raise ValueError(f"unsupported file type {ext!r}: use one of {sorted(FILE_TYPES)}")


def rrf(rankings: list[list[str]], c: int = RRF_C) -> dict[str, float]:
    """Reciprocal rank fusion: merge ranked lists of ids by rank alone. Each id scores 1 / (c + rank) in every list
    it appears in, so an id near the top of both lists wins. Returns {id: score}, best first."""
    fused = defaultdict(float)
    for ranked in rankings:
        for rank, key in enumerate(ranked, 1):
            fused[key] += 1 / (c + rank)
    return dict(sorted(fused.items(), key=lambda kv: kv[1], reverse=True))


# --- model servers ---
def server_healthy(url: str) -> bool:
    """True if the vLLM server at this URL answers its health check."""
    try:
        return httpx.get(f"{url}/health", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def _tmux_running(session: str) -> bool:
    return subprocess.run(["tmux", "has-session", "-t", session], capture_output=True).returncode == 0


def server_status() -> dict[str, str]:
    """Each server's state: "ready", "starting or failed" (its tmux session exists but it does not answer yet),
    or "stopped"."""
    return {s: "ready" if server_healthy(url) else "starting or failed" if shutil.which("tmux") and _tmux_running(s)
            else "stopped" for s, (url, _, _) in SERVERS.items()}


def start_servers(gpu: str | None = None, timeout: int = 900) -> dict[str, float]:
    """Start the embedder and reranker as vLLM servers, each in a detached tmux session (rag-embed, rag-rerank) that
    keeps running after this process ends, as in notebook 12. One at a time, so each measures the GPU memory left by the
    one before. gpu picks the GPU (CUDA_VISIBLE_DEVICES), else vLLM uses the first. A server already answering is left
    alone. Waits until each is ready; returns its startup seconds (0 if it was already running). Logs: deploy/logs/."""
    if not shutil.which("tmux"):
        raise RuntimeError("tmux is needed to run the servers in the background")
    if not VLLM.exists():
        raise RuntimeError(f"vLLM not found at {VLLM}: set VLLM_VENV to its venv")
    LOGS.mkdir(parents=True, exist_ok=True)
    seconds = {}
    for session, (url, model, args) in SERVERS.items():
        if server_healthy(url):
            print(f"{session}: already running at {url}")
            seconds[session] = 0.0
            continue
        log = LOGS / f"{session}.log"
        if _tmux_running(session):
            raise RuntimeError(f"tmux session {session} exists but {url} does not answer: see {log}, "
                               f"or stop it with `servers stop`")
        # A tmux session gets the tmux server's environment, not this process's: pass on the settings vLLM needs.
        env = {k: os.environ[k] for k in PASS_ENV if k in os.environ} | {"TOKENIZERS_PARALLELISM": "false"}
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        port = urlparse(url).port
        cmd = (f"{shlex.quote(str(VLLM))} serve {model} --host 127.0.0.1 --port {port} "
               + " ".join(shlex.quote(a) for a in args) + f" > {shlex.quote(str(log))} 2>&1")
        subprocess.run(["tmux", "new-session", "-d", "-s", session]
                       + [x for k, v in env.items() for x in ("-e", f"{k}={v}")] + [cmd], check=True)
        print(f"{session}: starting {model} on port {port}" + (f", GPU {gpu}" if gpu is not None else "") + f" (log {log})")
        t0 = time.perf_counter()
        while not server_healthy(url):
            if not _tmux_running(session):
                raise RuntimeError(f"{session} exited during startup; last log lines:\n"
                                   + "\n".join(log.read_text(errors="replace").splitlines()[-15:]))
            if time.perf_counter() - t0 > timeout:
                raise TimeoutError(f"{session} not ready after {timeout} s: see {log}")
            time.sleep(3)
        seconds[session] = round(time.perf_counter() - t0, 1)
        print(f"{session}: ready in {seconds[session]:.0f} s")
    return seconds


def stop_servers() -> None:
    """Stop the two servers by ending their tmux sessions. This frees their GPU memory and RAM."""
    for session in SERVERS:
        if shutil.which("tmux") and _tmux_running(session):
            subprocess.run(["tmux", "kill-session", "-t", session], capture_output=True)
            print(f"{session}: stopped")
        else:
            print(f"{session}: not running")


# --- models ---
class Models:
    """Qwen3-Embedding-4B and Qwen3-Reranker-4B over HTTP, with the same inputs as rag_server.py."""

    def __init__(self):
        """Set up the HTTP client for the servers and load the Qwen3 tokenizer (one small file, cached after the
        first download). Does not contact the servers."""
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer  # tokenizers alone: no torch

        self.name = EMBED_MODEL
        self.http = httpx.Client(timeout=600)
        self.tok = Tokenizer.from_file(hf_hub_download(RERANK_MODEL, "tokenizer.json"))  # the embedder uses the same one

    def n_tokens(self, text: str) -> int:
        """How many tokens the models see for this text."""
        return len(self.tok.encode(text, add_special_tokens=False).ids)

    def cut(self, text: str, max_tokens: int) -> str:
        """The text unchanged if it fits in max_tokens, else its first max_tokens tokens (the end is dropped)."""
        ids = self.tok.encode(text, add_special_tokens=False).ids
        return text if len(ids) <= max_tokens else self.tok.decode(ids[:max(max_tokens, 0)], skip_special_tokens=False)

    def embed(self, texts: list[str], query: bool = False) -> np.ndarray:
        """Unit vectors. A question gets the generic instruction; every input is cut to fit the server's 2,048 tokens."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        prefix = GENERIC_QUERY_PROMPT if query else ""
        room = MAX_SEQ_LENGTH - self.n_tokens(prefix) - 8  # a few tokens spare for the end-of-text token
        inputs = [prefix + self.cut(t, room) for t in texts]
        out = []
        for i in range(0, len(inputs), EMBED_BATCH):
            r = self.http.post(f"{EMBED_URL}/v1/embeddings", json={"model": EMBED_MODEL, "input": inputs[i:i + EMBED_BATCH]})
            r.raise_for_status()
            out += [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]
        v = np.asarray(out, dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def rerank(self, question: str, texts: list[str]) -> list[float]:
        """P("yes") for each text: prefix + "<Instruct>... <Query>... <Document>: text" (cut to 2,048 tokens) + suffix,
        split into vLLM's query and documents as in rag_server.py."""
        if not texts:
            return []
        head = f"<Instruct>: {GENERIC_RERANK_INSTRUCTION}\n<Query>: {question}\n<Document>: "
        room = RERANK_MAX_LEN - self.n_tokens(RERANK_PREFIX) - self.n_tokens(RERANK_SUFFIX) - self.n_tokens(head)
        documents = ["<Document>: " + self.cut(t, room) + RERANK_SUFFIX for t in texts]
        r = self.http.post(f"{RERANK_URL}/rerank", json={"model": RERANK_MODEL, "query": RERANK_PREFIX + head.removesuffix("<Document>: "),
                                                         "documents": documents})
        r.raise_for_status()
        scores = [0.0] * len(texts)
        for item in r.json()["results"]:
            scores[item["index"]] = item["relevance_score"]
        return scores


# --- the database store ---
class RAGStore:
    """Documents in SQLite (source of truth) and their chunk vectors in Chroma.

    Every write changes SQLite inside a transaction and Chroma before that transaction commits, so a Chroma error
    rolls SQLite back.
    """

    def __init__(self, store: Path | str = STORE):
        """Open (or create) the store in this folder: the SQLite file with its tables, the model clients, and the Chroma
        collection. Raises ValueError if the store's vectors come from another embedding model."""
        import chromadb
        from chromadb.config import Settings

        self.store = Path(store)
        self.store.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.store / "rag.sqlite")
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)
        self.models = Models()
        chroma = chromadb.PersistentClient(path=str(self.store / "chroma"), settings=Settings(anonymized_telemetry=False))
        # the collection keeps the metadata it was created with, so it records which model made its vectors
        self.vectors = chroma.get_or_create_collection("chunks", configuration={"hnsw": {"space": "cosine"}},
                                                       metadata={"embed_model": self.models.name}, embedding_function=None)
        stored = (self.vectors.metadata or {}).get("embed_model")
        if stored != self.models.name:
            raise ValueError(f"this store's vectors come from {stored!r}, not {self.models.name!r}: use a new store")


    def add_document(self, path: Path | str | None = None, *, text: str | None = None, pages: list[str] | None = None,
                     title: str | None = None) -> dict:
        """Add one document from a file (path), a text (one page), or a list of page texts (pages). Each page becomes
        one chunk. Returns the stored document. The title defaults to the file name."""
        pages = self._load(path, text, pages)
        title = title or (Path(path).stem if path else "untitled")
        chunks = self._chunk(pages)
        vectors = self.models.embed([self._embed_text(title, c["text"]) for c in chunks])  # before any write
        with self.db:
            doc_id = self.db.execute("INSERT INTO documents (title, n_pages, n_chunks) VALUES (?, ?, ?)",
                                     (title, len(pages), len(chunks))).lastrowid
            self._write_chunks(doc_id, title, self._number(doc_id, chunks), vectors)
        return self.get_document(doc_id)


    def get_document(self, doc_id: int) -> dict:
        """One document's row: id, title, n_pages, n_chunks. Raises KeyError if there is no such document."""
        row = self.db.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if row is None:
            raise KeyError(f"no document {doc_id!r}")
        return dict(row)

    def list_documents(self) -> list[dict]:
        """Every document's row, in id order."""
        return [dict(r) for r in self.db.execute("SELECT * FROM documents ORDER BY id")]

    def get_chunks(self, doc_id: int) -> list[dict]:
        """A document's chunks in order: id, seq, page, text. Raises KeyError for an unknown document, rather than
        returning an empty list that would look like a document without chunks."""
        self.get_document(doc_id)
        return [dict(r) for r in self.db.execute("SELECT id, seq, page, text FROM chunks WHERE doc_id = ? ORDER BY seq", (doc_id,))]


    def update_document(self, doc_id: int, path: Path | str | None = None, *, text: str | None = None,
                        pages: list[str] | None = None, title: str | None = None) -> dict:
        """Change the content (path, text or pages), the title, or both. New content replaces all the pages; either
        way the chunks are re-embedded, since the title is part of each chunk's vector."""
        doc = self.get_document(doc_id)
        new_content = path is not None or text is not None or pages is not None
        if not new_content and not title:
            raise ValueError("nothing to change: give a new file, text, pages or title")
        title = title or doc["title"]
        if new_content:
            pages = self._load(path, text, pages)
            n_pages = len(pages)
            chunks = self._number(doc_id, self._chunk(pages), self._next_seq(doc_id))  # new ids: old vectors cannot be mixed in
        else:
            n_pages, chunks = doc["n_pages"], self.get_chunks(doc_id)
            
        vectors = self.models.embed([self._embed_text(title, c["text"]) for c in chunks])  # before any write
        with self.db:
            self.db.execute("UPDATE documents SET title = ?, n_pages = ?, n_chunks = ? WHERE id = ?",
                            (title, n_pages, len(chunks), doc_id))
            old_ids = [r[0] for r in self.db.execute("SELECT id FROM chunks WHERE doc_id = ?", (doc_id,))]
            self._delete_chunk_rows(doc_id)
            self._write_chunks(doc_id, title, chunks, vectors)  # Chroma upsert first, ...
            stale = sorted(set(old_ids) - {c["id"] for c in chunks})
            if stale:
                self.vectors.delete(ids=stale)  # ... then remove the old vectors
        return self.get_document(doc_id)


    def delete_document(self, doc_id: int) -> dict:
        """Delete a document: its keyword rows, chunks, row and vectors, in one transaction (a Chroma error undoes the
        SQLite deletes). Returns the deleted document's row."""
        doc = self.get_document(doc_id)
        with self.db:
            self._delete_chunk_rows(doc_id)
            self.db.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            self.vectors.delete(where={"doc_id": doc_id})
        return doc

    # --- retrieval ---
    def search(self, question: str, top_k: int = TOP_K) -> list[dict]:
        """Keyword top 50 and vector top 50, fused with RRF; the top 20 reranked. Returns the top_k chunks, best first,
        with their document, page, reranker score (0-1) and rank in each first-stage search (None: not in its top 50)."""
        keyword = self._keyword_search(question)
        vector = self._vector_search(question)
        candidates = list(rrf([keyword, vector]))[:RERANK_POOL]
        if not candidates:
            return []
        rows = {r["id"]: r for r in self.db.execute(
            f"SELECT c.id, c.doc_id, c.page, c.text, d.title FROM chunks c JOIN documents d ON d.id = c.doc_id "
            f"WHERE c.id IN ({','.join('?' * len(candidates))})", candidates)}
        candidates = [k for k in candidates if k in rows]
        scores = self.models.rerank(question, [rows[k]["text"] for k in candidates])  # reads the plain chunk, as in notebook 10
        order = sorted(range(len(candidates)), key=lambda i: -scores[i])[:top_k]
        k_rank = {k: r for r, k in enumerate(keyword, 1)}
        v_rank = {k: r for r, k in enumerate(vector, 1)}
        return [{"chunk_id": k, "doc_id": rows[k]["doc_id"], "title": rows[k]["title"], "page": rows[k]["page"],
                 "score": round(scores[i], 4), "fused_rank": i + 1,
                 "keyword_rank": k_rank.get(k), "vector_rank": v_rank.get(k), "text": rows[k]["text"]}
                for i in order for k in [candidates[i]]]

    def _keyword_search(self, question: str) -> list[str]:
        """The ids of the RRF_POOL (50) chunks that best match the question's words, by SQLite FTS5's BM25 over title
        and text. Stopwords are dropped; any remaining word may match (OR). Empty if no word is left."""
        words = dict.fromkeys(w for w in re.findall(r"\w+", question.lower()) if w not in STOPWORDS)  # unique, in order
        if not words:
            return []
        match = " OR ".join(f'"{w}"' for w in words)  # quoted, so words such as AND or NEAR are not operators
        sql = ("SELECT c.id FROM chunks_fts JOIN chunks c ON c.rowid = chunks_fts.rowid "
               "WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?")
        return [r[0] for r in self.db.execute(sql, (match, RRF_POOL))]

    def _vector_search(self, question: str) -> list[str]:
        """The ids of the RRF_POOL (50) chunks closest in meaning to the question: the question is embedded with the
        query instruction and compared by cosine similarity in Chroma. Empty if the store has no vectors."""
        n = min(RRF_POOL, self.vectors.count())
        if n == 0:
            return []
        q = self.models.embed([question], query=True)
        return self.vectors.query(query_embeddings=q, n_results=n, include=["distances"])["ids"][0]

    # ------------------------------------------------------------ consistency
    def check(self, repair: bool = False) -> dict:
        """Compare SQLite with Chroma and the keyword index. With repair: delete vectors of chunks that no longer
        exist, embed chunks that have no vector, and rebuild the keyword index if it differs."""
        chunks = {r["id"]: dict(r) for r in self.db.execute("SELECT c.rowid, c.id, c.doc_id, c.text, d.title FROM chunks c JOIN documents d ON d.id = c.doc_id")}
        in_chroma = set()
        for offset in range(0, self.vectors.count(), 5000):
            in_chroma |= set(self.vectors.get(include=[], limit=5000, offset=offset)["ids"])
        orphans, missing = sorted(in_chroma - set(chunks)), sorted(set(chunks) - in_chroma)
        fts_rowids = {r[0] for r in self.db.execute("SELECT rowid FROM chunks_fts")}
        fts_ok = fts_rowids == {c["rowid"] for c in chunks.values()}
        report = {"documents": self.db.execute("SELECT COUNT(*) FROM documents").fetchone()[0], "chunks": len(chunks),
                  "vectors": len(in_chroma), "vectors without a chunk": len(orphans), "chunks without a vector": len(missing),
                  "keyword index in step": fts_ok}
        if repair:
            if orphans:
                self.vectors.delete(ids=orphans)
            if missing:
                rows = [chunks[i] for i in missing]
                vectors = self.models.embed([self._embed_text(r["title"], r["text"]) for r in rows])
                self._chroma_upsert([r["id"] for r in rows], vectors, [r["doc_id"] for r in rows])
            if not fts_ok:
                with self.db:
                    self.db.execute("DELETE FROM chunks_fts")
                    self.db.execute("INSERT INTO chunks_fts (rowid, title, text) SELECT c.rowid, d.title, c.text "
                                    "FROM chunks c JOIN documents d ON d.id = c.doc_id")
            report["repaired"] = True
        return report

    # --- helpers ---
    @staticmethod
    def _load(path, text, pages) -> list[str]:
        """The pages of the input: a file's pages (read_pages), the text as one page, or the given list of pages.
        Exactly one of the three must be given; a missing file raises FileNotFoundError."""
        if sum(x is not None for x in (path, text, pages)) != 1:
            raise ValueError("give exactly one of: a file path, a text, or a list of pages")
        if text is not None:
            return [text]
        if pages is not None:
            return list(pages)
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        return read_pages(path)

    @staticmethod
    def _embed_text(title: str, chunk: str) -> str:
        """What the embedder reads for a chunk: the document's title, then the chunk. The title lets a chunk be found
        by what its document is about (on ViDoRe industrial it gave the same gain as notebook 9's full header).
        Only the vector gets this text; the reranker and search results get the plain chunk."""
        return f"Title: {title}\n\n{chunk}"

    @staticmethod
    def _chunk(pages: list[str]) -> list[dict]:
        """One chunk per page, each {"page", "text"}, numbered from 1. A page with no text is skipped but keeps its
        number, so page 7 stays page 7. Raises ValueError if no page has text, as with a scanned PDF. The chunks get
        their ids later, from _number."""
        chunks = [{"page": i, "text": page.strip()} for i, page in enumerate(pages, 1) if page and page.strip()]
        if not chunks:
            raise ValueError("no text found (a scanned PDF has no text layer, and this system does no OCR)")
        return chunks

    @staticmethod
    def _number(doc_id: int, chunks: list[dict], first_seq: int = 0) -> list[dict]:
        """Give each chunk its seq and its id "<doc_id>-<seq>", e.g. "7-00003" (also its id in Chroma)."""
        return [c | {"id": f"{doc_id}-{first_seq + n:05d}", "seq": first_seq + n} for n, c in enumerate(chunks)]

    def _next_seq(self, doc_id: int) -> int:
        """One past the document's highest chunk number (0 if it has none). update_document numbers new content from
        here, so a new chunk never reuses an old chunk's id."""
        return self.db.execute("SELECT COALESCE(MAX(seq) + 1, 0) FROM chunks WHERE doc_id = ?", (doc_id,)).fetchone()[0]

    def _write_chunks(self, doc_id, title, chunks, vectors) -> None:
        """Inside the caller's transaction: chunk rows, keyword index rows, then the vectors."""
        for c in chunks:
            cur = self.db.execute("INSERT INTO chunks (id, doc_id, seq, page, text) VALUES (?, ?, ?, ?, ?)",
                                  (c["id"], doc_id, c["seq"], c["page"], c["text"]))
            self.db.execute("INSERT INTO chunks_fts (rowid, title, text) VALUES (?, ?, ?)", (cur.lastrowid, title, c["text"]))
        self._chroma_upsert([c["id"] for c in chunks], vectors, [doc_id] * len(chunks))

    def _delete_chunk_rows(self, doc_id: int) -> None:
        """Delete a document's chunks and their keyword index rows from SQLite (not its vectors in Chroma). The
        keyword rows go first and explicitly: an FTS5 table has no foreign key, so ON DELETE CASCADE cannot reach it."""
        self.db.execute("DELETE FROM chunks_fts WHERE rowid IN (SELECT rowid FROM chunks WHERE doc_id = ?)", (doc_id,))
        self.db.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))

    def _chroma_upsert(self, ids, vectors, doc_ids, batch: int = 1000) -> None:
        """Write vectors to Chroma under their chunk ids: added if new, replaced if the id exists (upsert). Each
        vector is labelled with its doc_id, so delete_document can remove all of a document's vectors in one call.
        Sent 1,000 at a time, as one very large request can exceed Chroma's batch limit."""
        for i in range(0, len(ids), batch):
            self.vectors.upsert(ids=ids[i:i + batch], embeddings=vectors[i:i + batch],
                                metadatas=[{"doc_id": d} for d in doc_ids[i:i + batch]])

    def close(self) -> None:
        """Close the HTTP connections to the model servers and the SQLite file. Chroma saves as it goes and needs no
        closing."""
        self.models.http.close()
        self.db.close()


# ---------------------------------------------------------------- command line
def _print_docs(docs: list[dict]) -> None:
    """Print documents as a table (id, pages, chunks, title) for the list command."""
    if not docs:
        print("no documents")
        return
    print(f"{'id':>5}  {'pages':>5}  {'chunks':>6}  title")
    for d in docs:
        print(f"{d['id']:>5}  {d['n_pages']:>5}  {d['n_chunks']:>6}  {d['title']}")


def main(argv: list[str] | None = None) -> int:
    """The command line: parse the command, run it on the store, print the result. Returns 0 on success and 1 on an
    error, printed as one line (a model server down, an unknown document, a bad file) instead of a traceback."""
    ap = argparse.ArgumentParser(description="RAG document store (SQLite + Chroma, Qwen3 embedder and reranker on vLLM).")
    ap.add_argument("--store", default=str(STORE), help=f"store folder (default {STORE})")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="add a .pdf, .txt or .md file")
    a.add_argument("file")
    a.add_argument("--title")
    sub.add_parser("list", help="list documents")
    sh = sub.add_parser("show", help="show one document")
    sh.add_argument("doc_id", type=int)
    sh.add_argument("--chunks", action="store_true", help="also print its chunks")
    u = sub.add_parser("update", help="change a document's file or title")
    u.add_argument("doc_id", type=int)
    u.add_argument("--file")
    u.add_argument("--title")
    d = sub.add_parser("delete", help="delete a document")
    d.add_argument("doc_id", type=int)
    s = sub.add_parser("search", help="retrieve the passages that best match a question")
    s.add_argument("question")
    s.add_argument("--top-k", type=int, default=TOP_K)
    c = sub.add_parser("check", help="compare SQLite with the vector database")
    c.add_argument("--repair", action="store_true")
    sv = sub.add_parser("servers", help="start, stop or show the embedder and reranker vLLM servers")
    sv.add_argument("action", choices=["start", "stop", "status"])
    sv.add_argument("--gpu", help="the GPU to start them on, e.g. 1 (default: vLLM's first visible GPU)")
    args = ap.parse_args(argv)

    if args.cmd == "servers":
        try:
            if args.action == "start":
                start_servers(args.gpu)
            elif args.action == "stop":
                stop_servers()
            for session, state in server_status().items():
                print(f"{session}: {state}  ({SERVERS[session][0]}, {SERVERS[session][1]})")
        except (RuntimeError, TimeoutError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        return 0

    try:
        store = RAGStore(args.store)
        if args.cmd == "add":
            doc = store.add_document(args.file, title=args.title)
            print(f"added {doc['id']}: {doc['title']!r}, {doc['n_pages']} pages, {doc['n_chunks']} chunks")
        elif args.cmd == "list":
            _print_docs(store.list_documents())
        elif args.cmd == "show":
            print(json.dumps(store.get_document(args.doc_id), indent=2, ensure_ascii=False))
            if args.chunks:
                for ch in store.get_chunks(args.doc_id):
                    print(f"\n--- {ch['id']} (page {ch['page']})\n{ch['text']}")
        elif args.cmd == "update":
            doc = store.update_document(args.doc_id, args.file, title=args.title)
            print(f"updated {doc['id']}: {doc['title']!r}, {doc['n_pages']} pages, {doc['n_chunks']} chunks")
        elif args.cmd == "delete":
            doc = store.delete_document(args.doc_id)
            print(f"deleted {doc['id']}: {doc['title']!r}")
        elif args.cmd == "search":
            hits = store.search(args.question, args.top_k)
            if not hits:
                print("no results")
            for n, h in enumerate(hits, 1):
                print(f"\n[{n}] {h['title']}, page {h['page']}  ({h['chunk_id']})  score {h['score']}, "
                      f"fused rank {h['fused_rank']}, keyword rank {h['keyword_rank']}, vector rank {h['vector_rank']}")
                print("    " + h["text"][:400].replace("\n", " ") + ("…" if len(h["text"]) > 400 else ""))
        elif args.cmd == "check":
            print(json.dumps(store.check(repair=args.repair), indent=2))
    except httpx.HTTPError as e:
        print(f"error: model server request failed ({e}). Are the servers running? "
              f"Start them with: python rag_system.py servers start [--gpu N]  "
              f"(embedder {EMBED_URL}, reranker {RERANK_URL})", file=sys.stderr)
        return 1
    except FileNotFoundError as e:
        print(f"error: file not found: {e.args[0]}", file=sys.stderr)
        return 1
    except (KeyError, ValueError) as e:
        print(f"error: {e.args[0] if isinstance(e, KeyError) else e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
