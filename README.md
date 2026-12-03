# Choosing a production RAG retrieval pipeline on ViDoRe V3

Which retrieval pipeline gives the best results within a **1 to 2 second** budget per query? Twelve notebooks benchmark text, image and agentic retrieval on 5 English subsets of [ViDoRe V3](https://huggingface.co/collections/vidore/vidore-benchmark-v3) (12,969 pages from 101 PDF documents, 1,489 queries). Then they check that better retrieval gives better answers, and serve the chosen pipeline with vLLM behind an MCP server.

## Result

**BM25 + Qwen3-Embedding-4B, fused with RRF, over pages that carry an LLM-written document header. Qwen3-Reranker-4B reranks the top 20.**

| | nDCG@5 | Time per query (median / p95) |
|---|---|---|
| Text hybrid alone | 0.589 | 0.02 s |
| **Recommended pipeline** | **0.663** | **0.48 / 0.70 s** |
| Best pipeline measured (Qwen3-VL-Embedding-8B + VL 2B reranker) | 0.668 | 8.8 s |
| Recommended pipeline, 2 held-out subsets never used for tuning | 0.654 | 0.68 to 0.91 s |
| Recommended pipeline, deployed (vLLM + MCP, one index of all 5 subsets) | 0.663 | 0.41 / 0.64 s |

![nDCG@5 against time per query for the main pipelines](pipeline_tradeoff.png)

All times are on one H100. nDCG@5 is the average over the three tuning subsets unless stated.

## What I learned

- **The reranker is the gain.** It adds 6.7 points, more than any other change, and takes 95% of the time.
- **Once a strong reranker is on top, the first stage matters much less.** Image retrieval beats text by 4.1 points alone, but only by 0.4 to 0.6 after reranking. That doesn't justify an 8B image model.
- **The cheap index trick works when documents look alike.** One LLM call per document writes a title and a one-line summary, which is prepended to every page. It helps on near-identical manuals and 10-K reports (+1.8 and +2.6), and does nothing on distinct reports.
- **Most popular add-ons didn't help here:** query rewriting, HyDE, chunking, per-page contexts, image descriptions, document-first retrieval, a bigger embedder, and an LLM agent that searches up to 3 times.
- **Retrieval is no longer the bottleneck for answers.** A 9B model answers 48.8% correctly from the pipeline's top 5, against 49.2% from the true relevant pages. The remaining errors are mostly reading errors.
- **Check the labels.** Some "misses" had the answer on unlabelled pages, and a few questions point to another bank's report. The retrieval scores are slightly pessimistic for every method.

## Method

- **Tuning vs held-out:** methods were chosen on industrial, computer_science and pharmaceuticals, then confirmed unchanged on finance_en and hr.
- **Metrics:** nDCG@5 (main), recall@20/50, the share of the top 5 from the wrong document, end-to-end latency (p50/p95), and answer correctness graded by a larger LLM judge (Qwen3.8-27B).
- **Deployment parity:** the served system was checked against the notebooks. It gives the same vectors and reranker scores, and the same nDCG@5 on all 1,489 queries. It was also load-tested (about 4 searches/s per reranker server).

## Repository

| Path | Contents |
|---|---|
| `1_…` to `12_….ipynb` | The experiments, in order (see [RAG.md](RAG.md) for what each answers) |
| [findings.md](findings.md) | All results, with the recommendation and what is still untested |
| [RAG.md](RAG.md) | Dataset, methods, metrics, and how to run everything |
| [deploy/](deploy/) | `rag_server.py` (MCP search server), `rag_system.py` (a document store you can add PDFs to, which starts its own vLLM servers), `test_rag_system_vidore.py` (its ViDoRe check), `requirements*.txt` |
| `*_runs.csv` | Per-query results behind every table |

The embedding and score caches (`text_embeddings/`, `page_image_embeddings/`, `rerank_scores/`, …, about 2.4 GB) are rebuilt by the notebooks and are not part of the repository.

## Running it

The notebooks need one GPU with about 24 GB free (an H100 was used) and the packages listed in [RAG.md](RAG.md#running-it). The deployed system:

```bash
cd deploy
pip install -r requirements.txt                       # main venv
uv venv ~/.venv-vllm --python 3.12 && VIRTUAL_ENV=~/.venv-vllm uv pip install -r requirements-vllm.txt
python rag_system.py servers start                    # embedder + reranker in vLLM
python rag_system.py add manual.pdf
python rag_system.py search "How do I replace the hydraulic filter?"
```

See [RAG.md](RAG.md#how-to-run-it) for every command.
