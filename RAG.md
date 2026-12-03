# RAG retrieval benchmark (ViDoRe V3)

Twelve notebooks that test page-level retrieval methods on five English ViDoRe V3 subsets, check whether better retrieval gives better answers, and then deploy the chosen pipeline as services. Methods are chosen on three subsets and checked on two held-out subsets. The aim is to choose a production retrieval pipeline that answers within about **1 to 2 seconds per query**.

This file explains what is tested and how to run it. The results and the recommendation are in [findings.md](findings.md). [RAG_TECH.md](RAG_TECH.md) is a general overview of RAG approaches.

## Dataset

Five subsets of [ViDoRe V3](https://huggingface.co/collections/vidore/vidore-benchmark-v3) on Hugging Face (`vidore/vidore_v3_<subset>`). Notebooks 1–8 choose the methods on the three tuning subsets. Notebook 9 checks the result on two held-out subsets that were never used to choose anything. Notebooks 10 and 11 use all five.

| Subset | Role | Documents | Pages | English queries |
|---|---|---|---|---|
| `industrial` | tuning | USAF technical manuals (27 documents) | 5,244 | 283 |
| `computer_science` | tuning | computer science textbooks (2 documents) | 1,360 | 215 |
| `pharmaceuticals` | tuning | FDA reports and presentation slides (52 documents) | 2,313 | 364 |
| `finance_en` | held out | bank annual reports, 10-K 2024 (6 documents) | 2,942 | 309 |
| `hr` | held out | European Commission reports on employment and labour markets (14 documents) | 1,110 | 318 |
| **all** | | 101 documents | 12,969 | 1,489 |

`energy` and `physics` are not used, because their documents are in French.

Each subset has three configs, each with a single `test` split:

| Config | Contents | Used for |
|---|---|---|
| `corpus` | one row per page: `corpus_id`, `image`, `markdown` (page text), `doc_id`, `page_number_in_doc` | the pages that are searched |
| `queries` | `query_id`, `query`, `answer`, `language`, `query_types`, `query_format`, `content_type`, ... | the questions |
| `qrels` | `query_id`, `corpus_id`, `score`, `bounding_boxes` | ground truth: which pages answer which query |

- **English queries only.** Each question is also translated into French, German, Italian, Portuguese and Spanish, with the same relevant pages. The documents are in English, so every notebook keeps only the English rows: 862 queries on the tuning subsets, 627 on the held-out subsets, 1,489 in all. Notebook 11 samples 100 of them per subset.
- **Each subset is indexed and evaluated on its own**, except in notebook 10, which also searches one index of all five subsets. A subset's `qrels` only cover its own pages, so a page from another subset always counts as not relevant.
- **Relevance is treated as yes/no.** `qrels.score` is 2 when the page holds the full answer and 1 when it holds part of it. The notebooks count both as relevant. A page with no `qrels` row is not relevant.
- **Queries usually have several relevant pages**, about 5 on average.

## Notebooks

Run them in order. Each later notebook builds on the methods the earlier ones recommended.

| Notebook | Question it answers | Models |
|---|---|---|
| [1_RAG_Text_Embedding](1_RAG_Text_Embedding.ipynb) | Which text retriever? Does picking the document first help? | BM25, Qwen3-Embedding-4B and 8B, RRF hybrid; Qwen3-1.7B for document summaries |
| [2_RAG_Image_Embedding](2_RAG_Image_Embedding.ipynb) | Does retrieving from the page image beat the text? Does fusing image and text help? | ColQwen2.5, Qwen3-VL-Embedding-2B and 8B, plus the text retrievers |
| [3_RAG_Text_Embedding_With_Image_Desc](3_RAG_Text_Embedding_With_Image_Desc.ipynb) | Does adding a VLM description of each page image to its text help text retrieval? | Qwen3-VL-2B-Instruct, BM25, Qwen3-Embedding-4B |
| [4_RAG_Chunking](4_RAG_Chunking.ipynb) | Does adding the document header or a per-page context, or splitting pages into chunks, help? | Qwen3-1.7B, BM25, Qwen3-Embedding-4B |
| [5_RAG_Rewrite_Query_HyDE](5_RAG_Rewrite_Query_HyDE.ipynb) | Does rewriting the query, expanding it with keywords, or HyDE help? | Qwen3-1.7B; BM25, Qwen3-Embedding-4B, Qwen3-VL-Embedding-8B |
| [6_RAG_Reranker](6_RAG_Reranker.ipynb) | How much does a reranker add, and which one fits the latency budget? Does the document header still help once a reranker is on top? | Qwen3-Reranker-0.6B and 4B, Qwen3-VL-Reranker-2B |
| [7_RAG_Agentic_multi_hop](7_RAG_Agentic_multi_hop.ipynb) | Does an LLM agent that searches several times find more relevant pages? | Qwen3.5-9B over the text hybrid |
| [8_RAG_Final_Pipeline](8_RAG_Final_Pipeline.ipynb) | How long does the recommended pipeline take per query, end to end? | BM25 and Qwen3-Embedding-4B over the header-augmented pages, Qwen3-Reranker-4B |
| [9_RAG_Held_Out_Subsets](9_RAG_Held_Out_Subsets.ipynb) | Does the recommendation hold on two subsets never used to choose anything (`finance_en`, `hr`)? | The recommended pipeline, unchanged; Qwen3-1.7B writes the new subsets' document headers |
| [10_RAG_Combined_Index](10_RAG_Combined_Index.ipynb) | What does it cost to search all five subsets in one index, with one generic instruction? | The recommended pipeline, in three setups: separate indexes, separate with a generic instruction, one combined index |
| [11_RAG_Answer_Quality](11_RAG_Answer_Quality.ipynb) | Does better retrieval give more correct answers? Are 3 pages enough? | Qwen3.5-9B answers from the retrieved pages; Qwen3.8-27B grades them against the reference answers |
| [12_RAG_Deployment_Test](12_RAG_Deployment_Test.ipynb) | Does the pipeline give the same results when served by vLLM behind an MCP server? How fast is it, for one user and for several? | Notebook 10's combined index and notebook 11's answering, with each model in its own vLLM server |

### Answer quality (notebook 11)

Qwen3.5-9B (non-thinking mode, greedy decoding, up to 300 new tokens) answers each question from the pages it is shown. Each page is its markdown, cut at 6,000 characters, under its document title. The same 500 questions (100 random English queries per subset, seed 0) are answered under five conditions:

| Condition | Pages shown |
|---|---|
| `no pages` | none: the model answers from its own knowledge |
| `hybrid, top 5` | text hybrid, no headers, no reranker |
| `pipeline, top 3` / `pipeline, top 5` | the recommended pipeline (header hybrid + 4B reranker) |
| `relevant pages` | up to 5 ground truth pages labelled relevant: the result with perfect retrieval, up to 5 pages |

Qwen3.8-27B (non-thinking mode, greedy decoding) then grades each answer against ViDoRe's reference `answer`. It is a different and larger model, so the answering model does not grade itself.

### Deployment (notebook 12)

The notebook starts four services, each in its own tmux session, and then tests them:

| Service | Port | Serves |
|---|---|---|
| vLLM, Qwen3-Embedding-4B | 8001 | `/v1/embeddings`: the query vector |
| vLLM, Qwen3-Reranker-4B | 8002 | `/rerank`: P(yes) for each (question, page) |
| vLLM, Qwen3.5-9B | 8003 | `/v1/chat/completions`: the answer |
| MCP server, `deploy/rag_server.py` | 8000 | MCP tools `search`, `ask`, `get_page` and `list_collections` at `http://127.0.0.1:8000/mcp` |

The MCP server holds the index (BM25 and the cached page vectors of all 12,969 pages, as in notebook 10's `combined` setup) and calls the three vLLM servers over HTTP. The notebook writes `rag_server.py` itself, from a `%%writefile` cell. Every server listens on 127.0.0.1 only and has no authentication.

The tests:

1. **Same models:** the servers' page vectors, reranker scores and answers are compared with the caches of notebooks 4, 10 and 11.
2. **Same retrieval:** all 1,489 queries are run through the MCP `search` tool and scored against notebook 10.
3. **Latency:** of `search`, for one user.
4. **Several users:** 1, 4, 8 and 16 users at once.

### Document store (`deploy/rag_system.py`)

A script outside the notebooks that turns the pipeline into a document system: documents can be added, read, updated, deleted and searched. It is not part of the benchmark. `deploy/test_rag_system_vidore.py` tests it on a ViDoRe subset.

| Part | Stored in | Role |
|---|---|---|
| Documents and chunks | SQLite, `rag.sqlite` | the master copy: each document's number (1, 2, 3…, never reused), title, page and chunk counts, and its text: one chunk per page, never split (the models read the first 2,048 tokens of a long page) |
| Keyword index | SQLite FTS5 | BM25 search over the chunks, with Porter stemming |
| Vectors | Chroma, `chroma/` | one Qwen3-Embedding-4B vector per chunk, of `Title: <title>` + the chunk |

- **Search is notebook 10's pipeline:** keyword top 50 and vector top 50, fused with RRF, the top 20 reranked by Qwen3-Reranker-4B, top 5 returned. It returns passages, not an answer.
- **Models:** the embedder and reranker as vLLM servers, with notebook 12's settings. `servers start` runs them, or notebook 12 does. The settings and prompts are imported from `rag_server.py`, so the two stay the same pipeline. Keyword search uses SQLite's BM25 instead of `bm25s`, so its ranking can differ slightly from the notebooks'.
- **Commands:** `servers start|status|stop`, `add`, `list`, `show`, `update`, `delete`, `search` and `check [--repair]` (`python deploy/rag_system.py --help`). It reads .pdf (no OCR), .txt and .md files.
- **Consistency:** SQLite is the source of truth. A failed write to Chroma rolls SQLite back, and `check --repair` rebuilds Chroma and the keyword index from SQLite.
- **Kept simple:** there are no collections, metadata or timestamps, and adding the same file twice stores it twice.
- **Status:** tested with the Qwen servers on a few made-up files: it sends the embedder and reranker exactly the same requests as `rag_server.py` and gets the same vectors and scores; every question found the right document and page first; adding, updating (content or title), deleting, `check --repair`, and the error cases (scanned PDF, unsupported file, another embedding model, servers down) all behaved. After the last changes (one chunk per page, `pages=`, `servers start|stop`), every command was run again with the real models: `servers start --gpu 1` had both servers ready in about 80 s, a PDF with a blank page kept its page numbers, and the ViDoRe test gave the same 0.559.
- **Quality on ViDoRe** (`deploy/test_rag_system_vidore.py`, industrial: 27 documents added whole with `pages=`, 5,039 pages with text, one chunk each; 283 English queries): nDCG@5 **0.559**, the same as notebook 10's best setup for that subset (0.558, with document headers) and 1.9 points above it without headers. The keyword and vector searches alone also score 1.3 to 1.8 points above notebook 10's, because the title is in both. Adding the 27 documents took 60 s; a search took 0.28 s median, 0.39 s p95.

#### How to run it

Run these from the RAG folder, in the main venv (`/home/coder/.venv`).

**Once:** in `deploy/`, `pip install -r requirements.txt` in the main venv, vLLM in its own venv (`uv venv ~/.venv-vllm --python 3.12 && VIRTUAL_ENV=~/.venv-vllm uv pip install -r requirements-vllm.txt`), and tmux. The two models download from Hugging Face on first start (about 16 GB).

**1. Start the model servers** (about 1.5 minutes; they keep running in tmux until stopped):

```
python deploy/rag_system.py servers start --gpu 1     # leave out --gpu to use GPU 0
python deploy/rag_system.py servers status            # rag-embed: ready, rag-rerank: ready
```

They need about 24 GB of GPU memory and 6 GB of RAM. Check `nvidia-smi` and the container's RAM first: a training run under `memwatch --limit-gb 28` counts the whole container's RAM and is killed if the servers push it over.

**2. Add documents and search** (the store is `deploy/store/`, created on first use):

```
python deploy/rag_system.py add manual.pdf --title "Pump P-100 manual"
python deploy/rag_system.py list
python deploy/rag_system.py search "What is the maximum discharge pressure?"
python deploy/rag_system.py show 1 --chunks
python deploy/rag_system.py update 1 --file manual_v2.pdf
python deploy/rag_system.py delete 1
python deploy/rag_system.py check
```

From Python, for an app or an LLM that should read the passages:

```python
import sys; sys.path.insert(0, "deploy")
from rag_system import RAGStore
store = RAGStore()
store.add_document("manual.pdf")                                   # a .pdf, .txt or .md file
store.add_document(pages=["page 1 text", "page 2 text"], title="Pump manual")   # text already extracted
for hit in store.search("What is the maximum discharge pressure?"):
    print(hit["title"], hit["page"], hit["score"], hit["text"][:200])
```

**3. Stop the servers** when done, to free the GPU and RAM:

```
python deploy/rag_system.py servers stop
```

**Test it on ViDoRe** (optional): `python deploy/test_rag_system_vidore.py --gpu 1` starts the servers if needed (and stops the ones it started), builds `deploy/test_store_industrial/` (about 1 minute), runs the 283 English industrial queries (about 1.5 minutes) and prints nDCG@5 against notebook 10. `--subset hr` tests another subset.

## Components

### First-stage retrievers

| Retriever | How it works |
|---|---|
| **BM25** ([`bm25s`](https://github.com/xhluca/bm25s)) | Keyword matching over the page markdown. Text is lowercased, English stopwords are dropped and words are stemmed. Each query word adds a weight based on how often it appears on the page, the page's length and how rare the word is. |
| **Dense text** (`Qwen/Qwen3-Embedding-4B`; 8B in notebook 1) | Embeds the page markdown and the query separately into one vector each (2,560 numbers for the 4B), and ranks pages by cosine similarity. The query gets a task instruction for its subset. Pages are cut at 2,048 tokens, which covers almost every page. |
| **Text hybrid** | Combines BM25 and dense 4B with Reciprocal Rank Fusion (RRF). It takes the top 50 of each list, and each page scores `1 / (60 + rank)` for every list it appears in. RRF uses ranks only, so the two retrievers' scores do not need to be on the same scale. |
| **ColQwen2.5** (`vidore/colqwen2.5-v0.2`) | Embeds the page **image** into about 750 patch vectors of 128 numbers, and the query into one vector per token. A page's score is MaxSim: each query token takes its best-matching patch, and those matches are summed. |
| **Qwen3-VL-Embedding** (`Qwen/Qwen3-VL-Embedding-2B` / `-8B`) | Embeds the page **image** into one vector (2,048 numbers for the 2B, 4,096 for the 8B), with an option to add the markdown as extra input. The query is embedded as text with an instruction. Pages are ranked by cosine similarity. |
| **Image + text fusion** | RRF of an image retriever's list with the BM25 and dense lists, with equal weights or the image list counted twice. |

### Changes to the index (notebooks 1, 3, 4, 6)

| Change | What it does |
|---|---|
| **Image descriptions** | Qwen3-VL-2B-Instruct describes each page's figures, charts or photos in up to 160 tokens, or replies `NONE` for text-only pages. The description is added to the end of the markdown before indexing. |
| **Document-header augmentation** | Qwen3-1.7B reads each document's first two pages and writes a title and one sentence on what the document covers. That header is added in front of every page of the document. This takes one LLM call per document. Notebook 6 reuses these headers as a first stage for the 4B reranker. |
| **Page context** (contextual retrieval) | On top of the header, Qwen3-1.7B writes 1–2 sentences placing each page in its document, from the header, the end of the previous page and the page itself. This takes one LLM call per page. |
| **Parent-child chunks** | Each page is split into roughly 200-token chunks on line boundaries. Each chunk is indexed separately, and a page scores its best chunk's score. Whole pages are returned. |
| **Document-first retrieval** | First picks the most likely documents, from generated document summaries or by adding up their pages' scores, then searches only within them. |

### Changes to the query (notebook 5)

Qwen3-1.7B writes three things for every query:
- a **rewrite**: a clearer, self-contained search query;
- **keywords**: related terms, used by BM25 only;
- a **HyDE** passage: a short hypothetical answer.

Each one is searched in place of the original query, alongside it with RRF, or appended to it.

### Rerankers (notebook 6)

A reranker reads the query and one candidate page together and scores how well the page answers the query. It reorders the top 20 or 50 pages from the first stage.

| Reranker | Reads | How the score is computed |
|---|---|---|
| `Qwen/Qwen3-Reranker-0.6B` / `-4B` | the query and the page markdown, up to 2,048 tokens | a causal LM is prompted to answer "yes" or "no". The score is P(yes), the softmax of the "yes" and "no" logits at the last position. No text is generated. |
| `Qwen/Qwen3-VL-Reranker-2B` | the query and the page image | loaded as a `sentence-transformers` CrossEncoder that outputs one "yes minus no" logit and applies a sigmoid. This is mathematically the same as the text reranker's P(yes). |

The 4B is also run on a third first stage, the text hybrid over header-augmented pages. In that run it reads either the plain page or the header + page; the two versions are cached separately.

### Agentic multi-hop search (notebook 7)

For each query, Qwen3.5-9B (non-thinking mode, greedy decoding) runs up to 3 rounds of the following:

1. **Search.** The first round uses the original question. The agent receives the 5 top-ranked pages it has not already seen.
2. **Read.** The agent reads the question, its notes from earlier rounds and the new pages' markdown (up to 3,000 characters each). It replies with JSON:
   - `relevant`: the new pages it needs for the answer;
   - `notes`: the facts found so far;
   - `next_query`: a search query for what is still missing, or `null` when it has enough.
3. **Stop or continue.** The loop stops when `next_query` is `null`, repeats an earlier search, or the third round is done.

Three final rankings are compared:
- the original search alone;
- the RRF of all the agent's searches;
- the pages the agent marked relevant first, followed by that fused ranking.

## Metrics

All metrics are computed per query and then averaged. The **macro average** is the plain mean of the subsets, so each subset counts equally whatever its size. Notebooks 1–8 average the three tuning subsets, notebook 9 the two held-out subsets, and notebooks 10 and 11 all five.

- **recall@K:** the share of a query's relevant pages that appear in the top K. It measures whether the evidence reaches the LLM. It cannot reach 1.0 at a small K when a query has more than K relevant pages: the best possible recall@5 is 0.83 to 0.87, depending on the subset.
- **nDCG@K:** how well the top K is ordered. A relevant page at rank r earns `1 / log2(r + 1)`, which is 1.00, 0.63, 0.50, 0.43 and 0.39 for ranks 1 to 5. The total is then divided by the best total possible for that query, so 1.0 means every relevant page is ranked first. **nDCG@5 is the main metric for comparing methods.**
- **Miss rate@K:** the share of queries with no relevant page in the top K. The notebooks split it by query type, query format and content type.
- **Wrong-document rate@5** (notebooks 1 and 4): the share of top-5 pages that come from a document with no relevant page for the query.

With 215 to 364 queries per subset, differences of 1 to 2 points are within noise. A gain is taken as real when it shows up on most subsets ([findings.md](findings.md) section 9 shows this check). The best possible recall@5 above was measured on the tuning subsets only.

Example of nDCG@5 for a query with 2 relevant pages:

| Retrieved order (✓ = relevant) | DCG | Ideal DCG | nDCG@5 |
|---|---|---|---|
| ✓ ✓ ✗ ✗ ✗ | 1.00 + 0.63 = 1.63 | 1.63 | 1.00 |
| ✗ ✓ ✓ ✗ ✗ | 0.63 + 0.50 = 1.13 | 1.63 | 0.69 |
| ✗ ✗ ✗ ✗ ✓ | 0.39 | 1.63 | 0.24 |

Recall@5 is 1.0 for the first two rows and 0.5 for the last; it ignores order.

- **Answer grades** (notebook 11): the judge replies `correct` (the key facts of the reference, no contradiction), `partial` (some key facts) or `incorrect`. An answer that says "NOT FOUND" counts as `not found` and is not sent to the judge. Results are the % of queries per grade, averaged over the five subsets. Read `correct` as a lower bound and `correct + partial` as an upper bound. With 100 queries per subset, differences under about 3 points are within noise.

**Latency** (notebooks 8 and 12) is wall-clock time per query, one query at a time unless stated. Notebook 8 times the pipeline inside the notebook. Notebook 12 times each stage on the server and the full round trip on the client, for the combined index.

## Running it

- **Hardware.** The runs used one H100 GPU. Notebooks 1–11 ran in a container with a **16 GiB RAM limit**, which is tighter than the GPU memory, so load models straight onto the GPU (`device_map=device`) rather than through CPU memory. Notebook 12 needs about **32 GiB of RAM**, because the three vLLM servers alone use about 9 GB. The limit was raised to 32 GiB for it. Going over the limit restarts the whole container (`memory.oom.group = 1`), which stops every process, tmux sessions included.
- **Packages.** Notebooks 1–7 have a `pip install` cell, covering `datasets`, `bm25s`, `PyStemmer`, `sentence-transformers`, `transformers` (4.51 or newer for Qwen3) and `accelerate`. Notebook 2 also needs `colpali-engine`, which pins `torch<2.14`. If pip changes the torch version, restart the kernel. Notebooks 8–11 have no install cell and expect these packages already installed. The runs used the venv at `/home/coder/.venv`, with torch 2.13, transformers 5.x and sentence-transformers 6.x. There is no requirements file.
- **GPU memory.** The embedder and the 4B reranker together take about 15 GiB in fp16. Notebook 11 loads one model at a time: Qwen3.5-9B (about 19 GB in bf16), then the Qwen3.8-27B judge (about 52 GB), which needs about 57 GiB free. The notebook stops if there is not enough. Set `JUDGE_MODEL = GEN_MODEL` to grade with the 9B instead, although it then grades its own answers.
- **Caches.** Embeddings, LLM generations and reranker scores are saved to disk on first use and loaded from there on later runs. Each file name includes the model name and a hash of the settings that affect it, so changing a prompt or limit creates a new file instead of reusing a stale one.

  | Folder | Contents |
  |---|---|
  | `text_embeddings/` | Qwen3-Embedding page vectors: markdown, with descriptions, document headers, contexts, chunks (all five subsets) |
  | `multimodal_embeddings/` | Qwen3-VL-Embedding page vectors: image, and image + markdown |
  | `page_image_embeddings/` | ColQwen2.5 patch vectors |
  | `generated_text/` | LLM output: page descriptions, document headers, page contexts, query rewrites and HyDE passages, agent traces, notebook 11's answers and judge grades |
  | `rerank_scores/` | reranker scores per (query, page), including notebook 10's scores for all five subsets |

- **Notebook 8** needs the document headers and header-augmented embeddings from notebook 4. It times the recommended pipeline (top 20 reranked, top 5 returned), runs the reranker live with no score cache, and appends each query's timings to `latency_runs.csv`. A rerun skips the queries already in that file, so delete it to time everything again.
- **Notebooks 9 and 10** append one row per query to `heldout_runs.csv` and `combined_runs.csv`, and resume the same way. Notebook 9 writes the held-out subsets' document headers and embeddings if they are missing. Notebook 10 needs the document headers from notebooks 4 and 9.
- **Notebook 11** needs the document headers and text embeddings from notebooks 4 and 9, and reuses notebook 10's reranker scores. It rewrites `answer_runs.csv` (one row per query and condition) on every run. Answers and grades are cached in `generated_text/`, so a rerun only generates what is missing.
- **Notebook 12** needs vLLM in its own venv, because vLLM pins its own torch version: `uv venv ~/.venv-vllm --python 3.12 && VIRTUAL_ENV=~/.venv-vllm uv pip install vllm`. Set `VLLM_VENV` if the venv is elsewhere. It also needs `pip install mcp` in the main venv. The run used vLLM 0.34 and mcp 2.3.
  - **Files it needs:** the document headers and header-augmented page vectors of notebooks 4 and 9, plus the caches of notebooks 10 and 11 for the comparisons. Run it from the RAG folder, with tmux installed and about 55 GB of free GPU memory.
  - **Servers:** they run in tmux sessions (`rag-embed`, `rag-rerank`, `rag-gen`, `rag-mcp`) and keep running after the kernel stops. Their logs are in `deploy/logs/`. A server that is already running is reused. The vLLM servers run on the first GPU (GPU 0). They keep running until you stop them with `tmux kill-session -t <session>` (or the notebook's `stop()` helper), or until the container restarts.
  - **Startup:** about 4 minutes, one server after another.
  - **Results:** test 2 appends one row per query to `deploy_runs.csv` and resumes the way notebooks 8–10 do.
- **`deploy/rag_system.py`**: step by step in [How to run it](#how-to-run-it). It needs the embedder and reranker servers running (about 24 GB of GPU memory and 6 GB of RAM; the 9B server is not needed). `python deploy/rag_system.py servers start [--gpu N]` starts them in tmux with notebook 12's settings and leaves them running; `servers status` and `servers stop` check and end them. They are the same tmux sessions as notebook 12's (`rag-embed`, `rag-rerank`), so either can start or stop them. It also needs `chromadb` and `pymupdf` in the main venv (the test used chromadb 1.5.9). Its store is `deploy/store/` (change it with `--store` or `RAG_STORE`). SQLite on a network drive is safe for one writing process at a time, so put a single server (FastAPI or MCP) in front of it before several users write at once.
- **Long runs.** Notebook 7's agent loop takes about 25 minutes for all three subsets, and RAM grows during it. Running it one subset per process keeps RAM low: each process saves its subset's traces and exits, and a final run loads the saved traces and only computes the metrics.

## Settings you may want to change

| Setting | Notebook | Default |
|---|---|---|
| `SUBSETS` | 1–8 (first config cell) | `industrial`, `computer_science`, `pharmaceuticals` |
| `SUBSETS` | 9; 10, 11 | `finance_en`, `hr`; all five (`TUNING + HELD_OUT`) |
| `EMBED_MODEL`, `EMBED_MODEL_8B` | 1, 2 | `Qwen/Qwen3-Embedding-4B`, `Qwen/Qwen3-Embedding-8B` |
| `QUERY_PROMPTS` | 1–11 | one task instruction per subset for the text embedder (built from `TOPICS` in 10 and 11) |
| `MAX_SEQ_LENGTH` | 1, 2 | 2,048 tokens per page |
| `RRF_POOL`, `RRF_C` | 1, 2 | 50 candidates per list, constant 60 |
| `ERROR_K` | 1, 2 | 5 and 20 (the cutoff for a miss) |
| `VISUAL_MODEL`, `PAGE_BATCH`, `SCORE_BATCH` | 2 | `vidore/colqwen2.5-v0.2`, 8, 64 |
| `QWEN_VL_MODEL`, `QWEN_VL_8B_MODEL`, `QWEN_VL_BATCH` | 2, 5–7 | `Qwen/Qwen3-VL-Embedding-2B` / `-8B`, 4 |
| `VLM_MODEL`, `VLM_MAX_SIDE`, `VLM_MAX_NEW_TOKENS` | 3 | `Qwen/Qwen3-VL-2B-Instruct`, 1,280 px, 160 tokens |
| `LLM_MODEL`, `PREV_CHARS`, `PAGE_CHARS` | 1, 4 | `Qwen/Qwen3-1.7B`, 1,200 and 6,000 characters |
| `EXPAND_MODEL` | 5 | `Qwen/Qwen3-1.7B` |
| `RERANK_MODELS`, `RERANK_MAX_LEN`, `RERANK_BATCH` | 6 | 0.6B, 4B and VL 2B rerankers, 2,048 tokens, 16 |
| `RERANK_RUNS` | 6 | each first stage with its top 20 and top 50 |
| `HEADER_RUNS` | 6 | the header-augmented text hybrid, reranked by the 4B reading the plain page or header + page (needs `4_RAG_Chunking`'s cached headers) |
| `SEARCH` | 7 | `text hybrid` (or `qwen3-vl 8b`) |
| `AGENT_MODEL`, `MAX_HOPS`, `PAGES_PER_HOP`, `PAGE_CHARS`, `MAX_NEW_TOKENS` | 7 | `Qwen/Qwen3.5-9B`, 3, 5, 3,000 characters, 300 tokens |
| `RERANK_POOL`, `TOP_K`, `RERANK_TOKEN_BUDGET`, `RESULTS` | 8–10 | 20 pages reranked, 5 returned, 16,384 padded tokens per reranker pass; `latency_runs.csv`, `heldout_runs.csv`, `combined_runs.csv` |
| `GENERIC_QUERY_PROMPT`, `GENERIC_RERANK_INSTRUCTION`, `SETUPS` | 10 | one instruction for all subsets; `separate`, `separate, generic`, `combined` |
| `N_PER_SUBSET` | 11 | 100 random English queries per subset (`None` for all 1,489) |
| `GEN_MODEL`, `JUDGE_MODEL` | 11 | `Qwen/Qwen3.5-9B`, `Qwen/Qwen3.8-27B` |
| `PAGE_CHARS`, `GEN_MAX_NEW_TOKENS`, `GEN_TOKEN_BUDGET`, `JUDGE_TOKEN_BUDGET` | 11 | 6,000 characters, 300 tokens, 32,768 and 8,192 padded tokens per batch |
| `CONDITIONS` | 11 | `no pages`, `hybrid, top 5`, `pipeline, top 3`, `pipeline, top 5`, `relevant pages` |
| `SERVERS` | 12 | one entry per vLLM server: tmux session, port, model and `vllm serve` arguments. GPU memory shares 0.14, 0.14 and 0.35 of the GPU; the 9B runs with `--max-model-len 16384 --max-num-seqs 64` |
| `VLLM_VENV`, `RESULTS` | 12 | `~/.venv-vllm` (also read from the environment), `deploy_runs.csv` |
| `EMBED_URL`, `RERANK_URL`, `GEN_URL`, `MCP_PORT` | 12 (environment variables read by `rag_server.py`) | `http://127.0.0.1:8001`, `:8002`, `:8003`; 8000 |
| `RAG_STORE` | `deploy/rag_system.py` | `deploy/store/` |
