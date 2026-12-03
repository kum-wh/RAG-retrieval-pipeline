# Interview questions on this project

Likely questions from an ML or search interviewer, with the points to cover. The numbers come from [findings.md](findings.md); the section is given in brackets. Answers marked **weak spot** are where the project has a gap. Say so plainly and give the fix.

## The 2-minute version

1. **Problem:** choose a RAG retrieval pipeline for PDF documents that answers within 1 to 2 s per query.
2. **Setup:** ViDoRe V3, 5 English subsets, 12,969 pages, 1,489 queries. Methods were chosen on 3 subsets and confirmed on 2 held-out ones.
3. **Tested:** BM25, dense and hybrid text retrieval, image embedders (ColQwen2.5, Qwen3-VL), image descriptions, chunking, document headers, query rewriting and HyDE, three rerankers, and an LLM agent.
4. **Result:** a text hybrid with document headers plus a 4B reranker on the top 20 scores 0.663 nDCG@5 in 0.48 s. The best pipeline measured scores 0.668 but takes 8.8 s.
5. **Checks:**
   - It holds on held-out data (0.654).
   - It gives more correct answers (48.8% vs 44.2%, level with perfect retrieval).
   - It scores the same when deployed with vLLM behind an MCP server (0.663 vs 0.662).
6. **Main lesson:** the reranker gives most of the gain. Most popular RAG add-ons did nothing on this data.

## Evaluation

**Why nDCG@5 and not accuracy or MRR?**
- Queries have about 5 relevant pages each, so a metric that scores only the first hit (MRR) misses most of the ranking.
- The answering model reads the top 5, so the first 5 positions are what matter.
- nDCG rewards relevant pages higher up. Recall@20/50 was also tracked, because it caps what the reranker can recover.

**How do you know a gain is real and not noise?**
- I check whether it shows up on every subset. Each subset is a different kind of document with its own 215 to 364 questions [9]:

  | Subset | Reranker gain | Header gain, with reranker |
  |---|---|---|
  | computer_science | +6.5 | −0.3 |
  | pharmaceuticals | +6.0 | +0.7 |
  | industrial | +7.3 | +1.8 |
  | hr | +7.8 | +0.3 |
  | finance_en | +12.6 | +2.5 |

- **The reranker wins on all 5 subsets by at least 6 points**, so its gain is certain.
- **The header helps only on the two collections with look-alike documents** (manuals, 10-Ks) and does nothing on the others. That is the case it was designed for, so the gain is real but narrow.
- Rule: a change counts if it helps on most subsets and adds at least about 1 point on average.
- **If pushed:** with only 5 subsets this can't settle very small differences. The next step would be a bootstrap: re-draw the question set at random many times and see how much the gain moves.

**How did you avoid overfitting to the benchmark?**
- Every choice was made on 3 tuning subsets. finance_en and hr were run once at the end, unchanged (0.654 vs 0.663). Every method ranked in the same order there [9].
- The document headers were generated from the documents, never from the queries.

**Graded relevance?**
- ViDoRe grades pages 2 (full answer) or 1 (partial). Scoring with the grades moved every retriever by 0.0 to +0.4 points and kept the order, so binary relevance was kept [1].

**How do you trust the LLM judge?**
- The judge (Qwen3.8-27B) is a different, larger model than the answerer (Qwen3.5-9B), so the answerer does not grade itself.
- 61 cases were checked by hand: the 41 queries with no labelled page shown, and 20 "not found" answers given the labelled page. This found label errors, such as a question pointing to another bank's report [10].
- Read `correct` as a lower bound and `correct + partial` as an upper bound.
- **Weak spot:** the judge's agreement rate with human grades was not measured. Fix: grade 100 answers by hand and report the agreement.

**Did the labels have problems?**
- Yes. Among the 41 queries whose shown pages had no labelled page, 24 had the answer on unlabelled pages anyway. True retrieval misses were about 3% [10].
- Label errors lower every method alike, so the comparisons hold, but the absolute scores are pessimistic.

## Retrieval design

**Why hybrid (BM25 + dense)?**
- BM25 wins on exact part numbers and specification codes in the technical manuals. Dense wins on paraphrased questions.
- Fusion gave the best industrial text score. On computer science it was slightly below dense alone, because RRF gives the weaker list an equal vote [1].

**What is RRF and why use it?**
- Each page scores the sum of 1/(60 + rank) over the lists it appears in.
- It uses ranks, not scores, so no score calibration is needed between BM25 and cosine similarity. It has one constant and nothing to tune.

**Bi-encoder vs cross-encoder?**
- The embedder encodes the query and the page separately: fast, and the page vectors are precomputed.
- The reranker reads the query and the page together, so it can match details, but it must run once per (query, page) pair. That's why it only sees the top 20.

**Why did the reranker shrink the gap between image and text retrieval?**
- The image model ranks better (0.630 vs 0.589), but both first stages have similar recall@50 (0.870 vs 0.853).
- The reranker reorders whatever the first stage finds, so the first stage mostly needs good recall, not good order [5].

**Why didn't the 8B embedder beat the 4B?**
- Both read the same extracted markdown, so the larger model has no more information. It also needs twice the GPU memory [1].

**Why didn't chunking help?**
- The 4B embedder reads whole pages (almost all fit in 2,048 tokens).
- A page scored by its best 200 tokens loses the rest of its evidence [3].

**Why didn't query rewriting or HyDE help?**
- ViDoRe queries are already clean, standalone questions. 56% of rewrites were unchanged.
- HyDE made up part numbers that matched the wrong pages.
- Rewriting would matter for conversational follow-ups, which this benchmark doesn't have [4].

**What does the document header do?**
- Many manuals and 10-Ks look alike page by page. The header names the document on every page, so fewer top-5 pages come from the wrong document (24% → 14% on finance_en before reranking).
- It costs one LLM call per document. It helps only when documents look alike [3, 9].

**Why did the agent lose to the reranker?**
- 73% of the time it stopped after one search.
- Its gain came from judging pages, and it is a weaker judge than a trained reranker: only 43% of its picks were relevant.
- It only saw 36% of the relevant pages, and it was slower (1.4 to 2.1 s) [6].

## Systems, scale and cost

**Where does the time go?**
- The reranker takes 455 of 476 ms. BM25, dense search and fusion take about 20 ms together [8].
- When deployed, the MCP layer adds about 3 ms [11].

**How many users can one GPU serve?**
- About 4.1 searches/s per reranker server. Above about 4 users at once, the p95 goes past 1.6 s [11].
- Rough cost: at about $3 per H100-hour (an assumption, not measured), that's about $0.0002 per search.

**How would you scale to 100M pages and 1,000 queries/s?**
- **Index:**
  - 2,560 floats per page is about 1 TB at 100M pages. Use shorter or quantized vectors (Qwen3-Embedding supports smaller dimensions; int8 or binary), plus an ANN index such as HNSW or IVF-PQ, sharded (FAISS, Milvus).
  - Move BM25 to a sharded Elasticsearch or OpenSearch index.
  - SQLite FTS5 and one Chroma collection are single-machine choices.
- **Reranker:**
  - Its cost grows with queries per second, not corpus size. 1,000 QPS at 4.1 per GPU is about 250 GPUs.
  - First levers: rerank the top 10 instead of 20 (half the work), FP8, batching by page length, caching frequent queries.
  - Then distill or fine-tune a smaller reranker. The off-the-shelf 0.6B was too weak (0.604) [5].
- **Recommendation-system parallel:** this is candidate generation (the hybrid) followed by an expensive ranker on a short list, the same cascade as in recommendation.

**Did the deployed system behave the same as the notebooks?**
- Page vectors matched at cosine similarity ≥ 0.9998, and nDCG@5 was 0.663 vs 0.662. 96.8% of queries scored exactly the same [11].
- Generated answers differ in wording: vLLM and transformers add numbers in a different order, so greedy decoding drifts after one token differs. The NOT FOUND decision matched on all 100 checked.

**How do documents get updated?**
- `rag_system.py` adds, updates and deletes documents by integer id, and keeps SQLite (text, BM25) and Chroma (vectors) in step. `check --repair` fixes drift between the two.

**Security?**
- The MCP server binds to 127.0.0.1 with no auth, which is fine for a demo only.
- Production needs auth, per-user document permissions, and care with prompt injection: retrieved pages are untrusted text that the answering model reads.

## Production and what's next

**How would you evaluate online?**
- A/B test or interleave against the current search. Track clicks on cited pages, answer thumbs up or down, and reformulated queries.
- Sample logged queries, label them with the LLM judge (validated on a human-graded subset), and add them to the offline set.

**What would you do with one more week?**
1. Fine-tune the reranker or the embedder on synthetic (query, page) pairs generated from the corpus, with hard negatives from sibling documents. Never use the test queries [13].
2. Test a title-only header against the full header with everything else the same, on industrial and finance_en.
3. Measure latency on the real production GPU.

**What would you do differently from the start?**
- Version control and a pinned environment from day one, and the per-subset gain table built into the evaluation code.
- An ablation plan that changes one thing at a time. The deployment check changed both the header and the BM25 implementation, so their effects can't be separated [11].

**What was the hardest bug?**
- The agent's JSON replies often lacked the closing `}` when it asked for another search, so 13 to 15% of first replies were lost.
- Fixing the parser raised the agent from 0.624 to 0.635. Without the fix, the agent would have been judged on a parsing bug [6].

**Why not use the best pipeline (0.668)?**
- It's 0.5 points better (within noise) for about 18 times the latency (8.8 s), and it needs an 8B image embedding model. It is out of budget.

**What would make you change the recommendation?**
- Collections that overlap in topic (cross-collection distractors were only 0.4% here) [9].
- Conversational queries, where rewriting would matter.
- Scanned documents with poor OCR, where image retrieval would win.
- A smaller GPU, where the 4B reranker might not fit the budget.

## Fundamentals they may test

- **BM25:** term frequency with saturation (k1) and length normalisation (b), times IDF. Both implementations here stem English words (`bm25s` with PyStemmer, SQLite FTS5 with its Porter tokenizer).
- **nDCG@k:** the sum of relevance / log2(rank + 1) over the top k, divided by the best possible ordering's value.
- **Recall@k:** the share of a query's relevant pages found in the top k.
- **Contrastive training for embedders:** an InfoNCE loss with in-batch and hard negatives. This is how you would fine-tune.
- **LLM rerankers (Qwen3-Reranker):** a decoder LM asked whether the page answers the query. The score is the probability of "yes" vs "no" on the next token.
- **ANN indexes:** HNSW is a graph search with high recall and memory cost. IVF-PQ clusters and compresses, trading recall for memory.
