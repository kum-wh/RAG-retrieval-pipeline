# Retrieval findings: ViDoRe V3

Results of the twelve notebooks described in [RAG.md](RAG.md). Methods were chosen on three tuning subsets (industrial, computer science, pharmaceuticals). Sections 1–8 are macro averages over those three unless a subset is named. Sections 9 and 10 use the two held-out subsets and all five, as stated there. nDCG@5 is the main metric, with binary relevance (graded relevance gives the same conclusions, section 1). A change counts as a real gain if it helps on most subsets and adds at least about 1 point on average. Smaller average differences are within noise (section 9 shows the check subset by subset). Section 9 checks the recommendation on two held-out subsets (finance_en, hr) and in one index shared by all five subsets. Section 10 checks that better retrieval gives more correct answers. Section 11 checks the pipeline once deployed as services.

## Recommendation

**Use the text hybrid (BM25 + Qwen3-Embedding-4B over the page markdown) as the first stage, and rerank its top 20 with Qwen3-Reranker-4B. Index each page with its document header in front, and let the reranker read the plain page.**

| | nDCG@5 | End-to-end time per query (p50 / p95) |
|---|---|---|
| Text hybrid alone | 0.589 | 0.02 s |
| Text hybrid + Qwen3-Reranker-4B, top 20 | 0.656 | 0.48 / 0.70 s |
| **Text hybrid with document headers + Qwen3-Reranker-4B, top 20** | **0.663** | **0.48 / 0.70 s** |

Times are for the whole pipeline, one query at a time on one H100 (notebook 8). The header changes only the index, so the plain and header rows take the same time.

- **It fits the 1 to 2 s budget with room to spare.** The median is 0.48 s, the p95 0.70 s and the worst query 1.0 s. The reranker takes 95% of that time (section 8).
- **It is the cheapest pipeline that comes close to the best score.** The best score measured is 0.668, from Qwen3-VL-Embedding-8B plus the VL 2B reranker on the top 50, at about 8.8 s per query.
- **It is text only.** You need the page markdown either way, because the text reranker reads it. An image first stage would add an 8B image embedding model for 0.4 to 0.6 points.
- **The reranker is where the gain comes from.** It adds 6.7 points, more than any other change tested here.
- **Cheap add-on: document-header augmentation.** Prepend an LLM-written title and one-line summary to every page before indexing. This takes one LLM call per document (notebook 4), or use a real document title where one exists.
  - With the reranker on top it adds +0.7 nDCG@5 at top 20. That is small, and it comes from the collections whose documents look alike: +1.8 on the industrial manuals and +2.5 on the finance 10-Ks, little on the other three (section 9).
  - It matches the plain pipeline's top-50 score while reranking only 20 pages.
  - The reranker should still read the plain page: reading the header as well lowered the score (section 5).

**It generalizes** (section 9). On two subsets never used to choose anything it scores 0.654, against 0.663 on the tuning subsets. With all five subsets in one index and one generic instruction it scores 0.662, against 0.659 with one index per subset.

**It gives more correct answers** (section 10). A 9B model answering from the top 5 gets 48.8% correct, against 44.2% from the text hybrid's top 5 and 49.2% from the relevant pages alone.

**It deploys unchanged** (section 11). Served by vLLM behind an MCP server, it scores 0.663 against notebook 10's 0.662 and answers a search in 0.41 s for one user. One server handles about 4 searches per second.

Everything else tested either does not help, or helps less than the reranker at a higher cost: larger embedders, image descriptions, chunking, page contexts, query rewriting, HyDE, document-first retrieval, the VL reranker, and the agent.

## Results at a glance

| Step | Notebook | Best option | nDCG@5 | vs text hybrid (0.589) |
|---|---|---|---|---|
| Text first stage | 1 | BM25 + Qwen3-Embedding-4B (RRF) | 0.589 | baseline |
| Bigger text embedder | 1 | hybrid with Qwen3-Embedding-8B | 0.593 | +0.4 (noise) |
| Image first stage | 2 | Qwen3-VL-Embedding-8B, page image | 0.630 | +4.1 |
| Image descriptions in the text | 3 | hybrid on markdown + description | 0.591 | +0.2 |
| Document header / page context / chunks | 4 | page + header + context | 0.598 | +0.9 |
| Document-first retrieval | 1 | page aggregation, top 3 documents | 0.555 | −3.4 |
| Query rewriting / HyDE | 5 | original + HyDE on the dense list | 0.596 | +0.7 |
| **Reranker** | 6 | **text 4B on the hybrid's top 20** | **0.656** | **+6.7** |
| Reranker + document headers | 6 | text 4B on the header-augmented hybrid's top 20 | 0.663 | +7.4 |
| Reranker on the image first stage | 6 | VL 2B on Qwen3-VL 8B's top 50 | 0.668 | +7.9 (8.8 s per query) |
| Agentic multi-hop search | 7 | Qwen3.5-9B agent, its picked pages first | 0.635 | +4.6 |
| End-to-end latency | 8 | header-augmented hybrid + text 4B, top 20 | 0.663 | 0.48 s p50, 0.70 s p95 |
| Held-out subsets | 9 | the same pipeline, unchanged, on finance_en and hr | 0.654 | held-out text hybrid 0.538 |
| One index for all five subsets | 10 | the same pipeline, generic instruction | 0.662 | 0.659 with one index per subset |
| Answer quality | 11 | Qwen3.5-9B answering from the pipeline's top 5 | 48.8% correct | 44.2% from the text hybrid's top 5 |
| Deployed as services | 12 | the same pipeline, one index, vLLM + MCP server | 0.663 | 0.41 s p50, 0.64 s p95; about 4.1 searches/s at most |

---

## 1. First stage: text retrievers (notebook 1)

| | BM25 | dense 4B | dense 8B | hybrid 4B | hybrid 8B |
|---|---|---|---|---|---|
| nDCG@5 | 0.533 | 0.587 | 0.583 | 0.589 | **0.593** |
| recall@20 | 0.686 | **0.742** | **0.742** | 0.739 | **0.742** |

- **The 8B embedder is no better than the 4B.** Every dense and hybrid variant is within 1 point of the others. Every model reads the same extracted markdown, so a larger model has no more information to work with. The 8B needs twice the GPU memory (about 16 GB against 8 GB).
- **BM25 only earns its place on the technical manuals.** On industrial it is 1.2 points behind dense, because exact part numbers and specification codes suit keyword matching. Fusing it there gives the best industrial text score (0.464). On the textbooks and reports dense is 5 to 10 points ahead, and on computer science the hybrid is below dense alone (0.704 against 0.719). RRF gives the weaker BM25 list an equal vote.
- **Results depend strongly on the subset.** Computer science is close to solved. Industrial is the hardest subset, at or below 0.464 for every text retriever.
- **Graded relevance changes nothing.** ViDoRe grades relevant pages 2 (fully) or 1 (partly); every table here counts both as 1. Scored with the grades, each retriever moves by 0.0 to +0.4 points (no subset by more than 0.8) and the order stays the same. A third of the queries (318 of 862) have no fully relevant page, and where one exists the retrievers already put it in the top 5 for 77% (BM25) to 83% (dense 4B) of queries.

## 2. First stage: image retrievers (notebook 2)

| | nDCG@5 | recall@20 | recall@50 |
|---|---|---|---|
| Text hybrid | 0.589 | 0.739 | 0.853 |
| ColQwen2.5 (image) | 0.622 | 0.763 | 0.853 |
| Qwen3-VL 2B (image) | 0.592 | 0.764 | 0.850 |
| **Qwen3-VL 8B (image)** | **0.630** | 0.775 | 0.870 |
| Text hybrid + Qwen3-VL 8B (RRF) | 0.616 | 0.773 | 0.871 |
| Text hybrid + 2x ColQwen2.5 (RRF) | 0.625 | **0.777** | 0.867 |

- **Image retrieval beats text on every subset, including the text-only textbooks.** The page image keeps layout, tables and figures that the markdown flattens.
- **Qwen3-VL 8B ties ColQwen2.5 with one vector per page instead of about 750.**
  - It is clearly better on the pharmaceutical slides and reports (0.665 against 0.608).
  - It is within 2 points on the manuals and textbooks.
  - It needs about 23 times less storage. ColQwen2.5 takes about 1 GB for industrial alone.
- **Model size matters for single-vector image embedding.** The 8B beats the 2B by 3.8 points. The gain is largest on industrial (+6.0) and pharmaceuticals (+4.2).
- **Adding the markdown to the image input does not help** (2B: 0.586 against 0.592).
- **Fusing image and text with equal weights hurts when the image list is clearly better.** BM25 and dense read the same markdown, so their two votes can outvote the image model. Fusion also adds no candidates for a reranker: Qwen3-VL 8B alone already reaches 0.870 recall@50.

## 3. Changing the text index (notebooks 1, 3, 4)

**Image descriptions (notebook 3) give no gain worth their cost.**
- The hybrid gains +0.2. The one real gain is BM25 on pharmaceuticals (+2.0), where chart titles and trends were missing from the OCR text.
- Dense retrieval does not move: a few sentences shift a whole page's vector very little.
- Only 14 to 23% of pages received a description, and most descriptions hit the 160-token limit (80% on industrial, 91% on computer science, 97% on pharmaceuticals).
- Describing all 8,917 pages took about 75 minutes.

**Document-header augmentation (notebook 4) is the one useful index change.**

| Index (text hybrid) | nDCG@5 | recall@20 | wrong document@5 | LLM calls |
|---|---|---|---|---|
| page (baseline) | 0.590 | 0.739 | 0.279 | 0 |
| **page + document header** | 0.596 | **0.760** | 0.253 | 81 |
| page + header + page context | **0.598** | 0.758 | **0.250** | 8,998 |
| 200-token chunks | 0.582 | 0.740 | 0.280 | 0 |

- **The header gives most of the gain for 81 LLM calls.** Recall@20 rises on every subset (industrial +3.6). Fewer top-5 pages come from the wrong document, so the header works as intended: it tells look-alike sibling manuals apart. With the 4B reranker on top, the gain shrinks to +0.7 nDCG@5 (section 5).
- **Per-page contexts add nothing on top of the header.** The page usually already names its own section, and the 1.7B model mostly restates the start of the page.
- **Chunking does not help.** The 4B embedder reads whole pages, and a page scored by its best 200 tokens loses the rest of its evidence.

**Document-first retrieval (notebook 1) loses to flat search.**
- **The idea has headroom.** Searching only the right documents would raise nDCG@5 to 0.692, because 38 to 41% of the top 5 on industrial and pharmaceuticals come from the wrong document.
- **The document pickers are not accurate enough.** They put a relevant document first for only 57 to 60% of queries, and each wrong pick removes every relevant page.
- **Every variant loses.** The best reaches 0.555, against 0.589 for flat search.
- **A softer approach works better.** Putting the document's identity into each page's text (the header above) lets it shift the ranking without excluding anything.

## 4. Changing the query (notebook 5)

| Retriever | original | rewrite | HyDE | original + HyDE (RRF) |
|---|---|---|---|---|
| Qwen3-VL 8B | **0.630** | 0.625 | 0.622 | 0.629 |
| dense 4B | **0.587** | 0.581 | 0.572 | 0.585 |
| text hybrid | 0.589 | 0.591 | 0.591 | **0.596** |

- **Neither embedding model gains from any query change.** The ViDoRe queries are already clean, standalone questions.
- **56% of the rewrites are the original query** apart from case and punctuation.
- **HyDE invents details.** Qwen3-1.7B makes up part numbers and procedures that match the wrong pages. Only computer science gains, where general knowledge matches the textbooks.
- **Keyword-format queries lose the most** under almost every variant: the added words dilute a short, precise query.
- **Rewriting would matter for conversational follow-up questions**, which this benchmark does not have.

## 5. Reranking (notebook 6)

nDCG@5 for the first stage alone, then with each reranker on its top 20 / top 50:

| First stage | no reranker | text 0.6B | text 4B | VL 2B |
|---|---|---|---|---|
| text hybrid | 0.589 | 0.604 / 0.600 | **0.656** / 0.661 | 0.658 / 0.664 |
| Qwen3-VL 8B | 0.630 | 0.613 / 0.602 | 0.662 / 0.665 | 0.667 / **0.668** |

| Reranker | Time per query, top 20 | Time per query, top 50 |
|---|---|---|
| text 0.6B | 0.28 s | 0.55 s |
| **text 4B** | **0.55 s** | 1.2 s |
| VL 2B (page image, about 1,800 tokens per page) | 5.5 s | 8.8 s |

Times are medians on one H100, from a small timing sample in notebook 6. Notebook 8's full run, with prompts batched by length, measures the 4B on the top 20 at 0.46 s (section 8).

- **The 4B reranker is the largest gain in the whole series.**
  - It adds 6.7 points to the text hybrid at top 20.
  - The gain is largest on the industrial manuals: +7.4 for the text hybrid at top 20, and up to +9.1 at top 50.
- **A strong reranker makes the first stage matter much less.**
  - The 4.1-point gap between Qwen3-VL 8B and the text hybrid shrinks to 0.4 to 0.6 points.
  - The first stage still sets how many relevant pages the reranker can see: recall@50 is 0.870 for Qwen3-VL 8B against 0.853 for the text hybrid.
- **The 0.6B reranker is too weak to use.** It lowers Qwen3-VL 8B by 1.7 to 2.8 points, and it is worse with more candidates.
- **The VL 2B reranker ties the text 4B at about 10 times the latency.**
  - It is ahead on industrial (+0.9) and computer science (+1.0).
  - It is behind on pharmaceuticals (−1.1), where it falls below no reranking at all (0.654 against 0.664). Qwen3-VL 8B already ranks the pharmaceutical slides well, and the smaller VL reranker does worse.
- **Document headers help a little before the reranker, not inside it.**

  | 4B reranker, top 20 | industrial | CS | pharma | macro |
  |---|---|---|---|---|
  | plain text hybrid | 0.539 | **0.769** | 0.659 | 0.656 |
  | header-augmented hybrid, reranker reads the plain page | **0.557** | 0.767 | 0.665 | **0.663** |
  | header-augmented hybrid, reranker reads header + page | 0.546 | 0.754 | **0.675** | 0.658 |

  - **The header's first-stage recall gain mostly survives the reranker.** Recall@20 rises from 0.740 to 0.760, and that becomes +0.7 nDCG@5 and +1.1 nDCG@10 after the reranker, both small.
  - **Reading the header in the reranker helps only pharmaceuticals** (+1.0, the best pharmaceuticals score of any pipeline). It hurts the other two (industrial −1.1, computer science −1.3). A likely reason is that pharmaceutical headers name a specific drug or report, while industrial manual titles look alike and computer science has only two documents.
- **The 8B rerankers were not run.** Qwen reports the text 8B as no better than the 4B. The VL 8B would be even slower than the VL 2B, outside the latency budget.

## 6. Agentic multi-hop search (notebook 7)

The agent is Qwen3.5-9B, searching the text hybrid up to 3 times and reading 5 pages per search.

| Ranking | nDCG@5 | recall@5 | recall@20 |
|---|---|---|---|
| single search | 0.589 | 0.546 | 0.740 |
| agent: all its searches fused | 0.598 | 0.555 | 0.744 |
| agent: pages it marked relevant first | **0.635** | 0.560 | 0.746 |
| *text hybrid + 4B reranker, top 20* | *0.656* | | |

- **The agent usually stops after one search.** 73% of queries do. Only 230 of 862 searched again.
- **The extra searches add little**: +0.9 nDCG@5 and +0.4 recall@20.
- **The gain comes from the agent judging pages.** Putting its picked pages first adds 4.6 points, so the agent mostly acts as a reranker of the pages it read.
- **Multi-hop and enumerative queries gain no more than the others:**

  | Query type | nDCG@5 gain |
  |---|---|
  | multi-hop | +5.1 |
  | enumerative | +4.4 |
  | extractive | +5.4 |
  | numerical | +7.1 |

- **The weak point is the agent's judgement.**
  - If it marked exactly the relevant pages among those it read, it would reach 0.715.
  - In practice it marks 80% of the relevant pages it reads, but only 43% of its picks are relevant.
  - It has no way to rank its picks against each other.
- **Coverage is a second limit.** Only 36% of the relevant pages are ever shown to the agent, and for 11% of queries none are.
- **It is slower and weaker than the reranker.**
  - The agent makes 1 to 3 calls to a 9B model per query, each reading about 4,000 tokens.
  - The batched run took 1.4 to 2.1 s per query, and a single query on its own would take longer.
- **A parsing bug was fixed first.** The model often left out the closing `}` of its JSON reply when it asked for another search. Before the fix, 13 to 15% of first replies were lost and the agent scored 0.624.

## 7. Where retrieval still fails

- **Open-ended queries are the hardest everywhere.**
  - On industrial, text retrievers miss 45 to 69% of them in the top 5.
  - Even Qwen3-VL 8B misses 19% in the top 20.
- **Keyword-format queries** (a list of terms, not a question) are a weak spot for ColQwen2.5: it misses 10.5% on industrial and 8.8% on pharmaceuticals in the top 20, against 5.3% and 0% for Qwen3-VL. Every query-rewriting method makes them worse.
- **Charts on pharmaceuticals** are the hardest content type: 4 to 11% missed in the top 20. BM25 misses 25% of them in the top 5.
- **Look-alike documents** are the main cause of errors on industrial and pharmaceuticals. About a third of the top 5 still comes from a document with no relevant page, even with the document header.
- **Computer science is nearly solved.** Almost no query misses in the top 20, so the differences there are only in ordering.

## 8. Cost

| Component | Index size | GPU memory | Time |
|---|---|---|---|
| BM25 | small | none (CPU) | seconds |
| Qwen3-Embedding-4B | 2,560 numbers per page | about 8 GB | a few minutes per subset |
| Qwen3-VL-Embedding-8B | 4,096 numbers per page | about 16 GB | under an hour for 8,917 pages |
| ColQwen2.5 | about 750 × 128 numbers per page (about 1 GB for industrial) | about 3B model | not recorded |
| Qwen3-Reranker-4B | none | 4B model | 0.46 s per query (top 20) |
| Document headers (Qwen3-1.7B) | none | 1.7B model | seconds (81 calls) |
| Image descriptions (Qwen3-VL-2B) | none | 2B model | about 75 minutes for 8,917 pages |

**End-to-end latency of the recommended pipeline (notebook 8).** The first stage returns 20 pages, the 4B reranker scores them, and the top 5 are returned. All 862 English queries, one at a time on one H100, with no cached scores (nDCG@5 0.663):

| Stage | median | p95 | worst |
|---|---|---|---|
| BM25 (top 50) | 0.3 ms | 0.4 ms | 2 ms |
| Dense: embed the query, search (top 50) | 20 ms | 24 ms | 69 ms |
| RRF: combine the lists, keep the top 20 | <0.1 ms | 0.1 ms | 0.1 ms |
| Rerank the 20 pages, keep the top 5 | 455 ms | 673 ms | 1,001 ms |
| **Total** | **476 ms** | **698 ms** | **1,022 ms** |

- **The reranker takes 95% of the time.** The first stage takes about 20 ms.
- **Latency follows page length.** The median is 0.60 s on industrial (long manual pages), 0.49 s on computer science and 0.32 s on pharmaceuticals (short slides).
- **Batch the reranker's candidates by length**, so short pages are not padded to the length of the longest one.
- **Both models together use 15 GiB of GPU memory** in fp16.

## 9. Held-out subsets and one shared index (notebooks 9, 10)

**Held-out subsets (notebook 9).** The pipeline was run unchanged on finance_en (6 bank 10-K reports, 2,942 pages) and hr (14 European Commission reports, 1,110 pages).

| nDCG@5 | finance_en | hr | held-out avg | tuning avg |
|---|---|---|---|---|
| text hybrid | 0.524 | 0.552 | 0.538 | 0.589 |
| header hybrid | 0.595 | 0.546 | 0.571 | 0.596 |
| hybrid + 4B reranker, top 20 | 0.649 | 0.629 | 0.639 | 0.656 |
| **header hybrid + 4B reranker, top 20** | **0.675** | **0.632** | **0.654** | **0.663** |

- **Every method ranks in the same order as on the tuning subsets.** The reranker adds 8 to 13 points.
- **The header helps when documents look alike, and only then.** On finance_en (six 10-Ks with the same structure) it adds 2.6 points to the final pipeline, and the share of the top 5 from a wrong document falls from 24% to 14% before reranking. On hr (14 reports on different topics) it changes nothing.
- **Latency follows page length.** The median is 0.91 s on finance_en and 0.68 s on hr, against 0.48 s on the tuning subsets, because the pages are longer (median 3,800 and 3,100 characters). Every query finished within 1.2 s.

**One index for all five subsets (notebook 10).** 12,969 pages in 101 documents, 1,489 English queries. A single index cannot know which collection a question is about, so it uses one generic instruction ("Given a question, retrieve the document page that answers it") instead of one per subset. Averages here are over all five subsets.

| nDCG@5, average of the 5 subsets | one index per subset | per subset, generic instruction | one index, generic instruction |
|---|---|---|---|
| text hybrid | 0.569 | 0.566 | 0.560 |
| header hybrid | 0.585 | 0.580 | 0.573 |
| hybrid + 4B reranker, top 20 | 0.649 | 0.656 | 0.655 |
| **header hybrid + 4B reranker, top 20** | **0.659** | **0.667** | **0.662** |

- **Pages from other collections rarely reach the top 5**: 0.4% after the reranker, and 2.5% for BM25 alone. These collections cover distinct topics, so the hard distractors are the look-alike documents within each one.
- **Mixing costs the first stage under 1 point, and the final pipeline 0.4.**
- **The generic instruction costs the dense retriever 1.4 points but not the final pipeline**, which scores higher or equal on every subset. The topic in the reranker instruction does not help, so one index needs no per-collection instructions.
- **The header's gain does not grow in one index** (+1.0 nDCG@5 after the reranker with separate indexes, +0.7 combined).
- **Not tested:** collections that overlap in topic, such as two sets of bank reports, which would compete more. A filter by collection may then be needed.

**Is a gain real? Check it subset by subset (notebook 10, one index per subset).** A gain that shows up on every subset is real. One that shows up on only some is real only where there is a reason for it. Gains in nDCG@5 points:

| Subset | Reranker (4B, top 20) | Header, no reranker | Header, with reranker |
|---|---|---|---|
| computer_science | +6.5 | +0.3 | −0.3 |
| pharmaceuticals | +6.0 | −0.7 | +0.7 |
| industrial | +7.3 | +2.2 | +1.8 |
| hr | +7.8 | −0.9 | +0.3 |
| finance_en | +12.6 | +7.2 | +2.5 |
| **average of 5** | **+8.0** | **+1.6** | **+1.0** |

- **The reranker's gain is certain.** It is at least +6 on every subset, far more than the subsets differ from each other.
- **The header's gain is real but narrow.** It comes from the two collections whose documents look alike (industrial manuals, finance 10-Ks). On the other three it is between −0.9 and +0.7, which is noise.
- **Rule used in this file:** a change counts if it helps on most subsets and adds at least about 1 point on average. Otherwise the result names the subsets it helps and why.
- The subsets differ in their questions (noise) and in their documents (a real difference), so this table shows *where* a change helps. With 3 to 5 subsets it confirms large, consistent gains, not small ones.

## 10. Answer quality (notebook 11)

Qwen3.5-9B answers each question from the pages it is shown, and Qwen3.8-27B grades the answer against ViDoRe's reference answer. 100 random queries per subset over all five subsets, 500 in all, the same queries in every condition. Retrieval is the recommended pipeline with one index per subset.

| % of queries, average of the 5 subsets | correct | partial | incorrect | not found | median prompt tokens |
|---|---|---|---|---|---|
| no pages | 17.2 | 37.4 | 41.4 | 4.0 | 72 |
| text hybrid, top 5 | 44.2 | 33.4 | 7.4 | 15.0 | 3,395 |
| pipeline, top 3 | 44.8 | 38.0 | 6.4 | 10.8 | 2,114 |
| **pipeline, top 5** | **48.8** | **34.0** | **6.4** | **10.8** | **3,488** |
| relevant pages only (perfect retrieval) | 49.2 | 29.6 | 6.6 | 14.6 | 1,934 |

- **The reranker's gain carries through to the answers**: 4.6 points more correct with the pipeline's top 5 than with the hybrid's, and more on every subset (+3 to +7).
- **Give the answering model 5 pages, not 3.** Top 3 gives 4 points fewer correct answers, lower on every subset.
- **The pipeline is level with perfect retrieval.** At least one relevant page is shown for 92% of queries, and the remaining errors are mostly reading errors. A better answering model or prompt has more to gain now than better retrieval.
- **When no labelled page is shown (8% of queries), the shown pages often hold the answer anyway.** A check of those 41 queries found the answer, or part of it, on unlabelled pages for 24 of them. True retrieval misses are about 3% (14 of 500). The relevance labels are incomplete, so the retrieval scores in the earlier sections are slightly pessimistic for every method.
- **The ground truth has some errors.** 4 of the 92 finance questions that name a bank have their labelled page in another bank's report. Of 20 queries that said "not found" when given their only labelled page, 6 have a faulty question or reference, 3 are unreadable charts or tables, and 11 have the answer on the page and the model missed it (4 needed a small calculation). These errors lower every condition alike, so the comparisons hold.
- **Open-ended questions are the hardest**: 27–28% correct with the pipeline's top 5 or with perfect retrieval. Extractive, boolean and numerical questions reach 53–64% with the pipeline's top 5, and 59–65% with perfect retrieval.
- **The judge is approximate.** Read `correct` as a lower bound and `correct + partial` as an upper bound. Differences under about 3 points are within noise at 500 queries.

## 11. Deployment (notebook 12)

The pipeline was served as services: one vLLM server per model (Qwen3-Embedding-4B, Qwen3-Reranker-4B, Qwen3.5-9B) and an MCP server that holds the index and offers `search` and `ask` tools. It uses notebook 10's setup: one index for all five subsets and the generic instruction. All 1,489 English queries went through the MCP `search` tool, one at a time, on one H100.

| Test | Result |
|---|---|
| Same models as the notebooks | page vectors: cosine similarity at least 0.9998; reranker scores: mean difference 0.0015, same top 5 for 97 of 100 queries; answers: same NOT FOUND decision on all 100, identical text on 48 |
| Same retrieval | nDCG@5 0.663 against 0.662 in notebook 10; 96.8% of queries score exactly the same |
| Search time, one user | 0.41 s median, 0.64 s p95, 0.75 s worst (client round trip) |

- **Deployment adds no measurable cost.** It is faster than notebook 8 (0.41 against 0.48 s median) while searching one index of all 12,969 pages. The reranker takes 392 of the 412 ms. BM25, dense search and fusion take about 15 ms together, and the MCP layer about 3 ms.
- **Answers differ in wording, not in substance.** vLLM and transformers do the same arithmetic in a different order, so greedy decoding takes a different path once one token differs. Most answers share their opening.

**The reranker limits how many users one server can take.** Throughput levels off at about 4.1 searches per second, so beyond 4 users at once each search just waits longer:

| Users at once | Searches / s | Median | p95 |
|---|---|---|---|
| 1 | 2.5 | 0.40 s | 0.61 s |
| 4 | 4.1 | 0.92 s | 1.60 s |
| 8 | 4.1 | 1.85 s | 3.00 s |
| 16 | 4.1 | 3.51 s | 5.84 s |

- **Up to about 4 users stay inside the 1 to 2 s budget.** For more, in order of effort: rerank the top 10 instead of 20 (about half the work, quality not measured), run a second reranker server, or use a second GPU.
- **The document store (`deploy/rag_system.py`) keeps the quality.** On industrial (27 documents, one chunk per page) it scores 0.559 nDCG@5, the same as notebook 10 with document headers (0.558), although it puts only a "Title:" line on each page and uses SQLite's BM25 instead of `bm25s`. This one run does not show that a title alone matches the full header: the title and the BM25 change were not tested apart, and only on one subset.

## 12. Not worth building on this evidence

- **A query router** that picks between these pipelines per query (not measured, reasoned from the results above).
  - After the 4B reranker, the pipelines differ by about 1 point or less. The best choice per subset moves the score by about 1 point.
  - A routing LLM call would add 0.2 to 1 s and make mistakes of its own.
  - Hard query types do not gain more from the heavier paths (agent, VL reranker).
  - A router would make sense to choose between **separate document collections**, or to send exact-number questions to a table or database lookup. That is a different problem from the one benchmarked here.
- **Document-first retrieval:** it needs a document picker that is right about 90% of the time at the top-1 document.
- **The agentic loop:** it would need much better page judgement and coverage, or truly multi-step question sets.
- **The VL reranker:** only for offline or batch use with no latency budget.

## 13. Still untested

1. **Latency on the production hardware.** Notebooks 8 and 12 timed the pipeline on an H100, and a smaller GPU will be slower. Concurrent load was measured on the H100 only: the reranker caps one server at about 4 searches per second (section 11).
2. **Fine-tuning the embedder or the reranker** on synthetic (query, page) pairs from the corpus, with hard negatives from sibling documents. Never use the test queries to generate the training pairs.

## Facts about the data that shape these results

- **Most queries are answered by one document.** In 92% of industrial queries, all relevant pages come from 1 of the 27 documents. Multi-document queries are 8% of industrial, 14% of pharmaceuticals and 2% of computer science.
- **Queries have about 5 relevant pages each**, often spread across a document rather than on neighbouring pages.
- **Hub pages mislead BM25.** Industrial has many tables of contents, publication lists and index pages, and every page repeats its manual number.
- **Almost every page fits the models' 2,048-token limit**, so truncation is not a cause of errors.
