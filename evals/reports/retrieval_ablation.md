# Retrieval Ablation Benchmark Report

- **Dataset Path:** `evals/datasets/golden_curated.json`
- **Total Queries in Dataset:** 65
- **Answerable Queries Evaluated:** 57
- **Unanswerable / Adversarial Queries Excluded from IR Averages:** 8

## Summary Metrics Table

| Configuration | Recall@3 | Recall@5 | Recall@10 | Precision@5 | MRR@10 | NDCG@5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense Only (Flat)** | 0.5852 | 0.7222 | 0.8538 | 0.3333 | 0.6203 | 0.5970 |
| **Sparse BM25 Only** | 0.4700 | 0.5197 | 0.6560 | 0.2105 | 0.4763 | 0.4376 |
| **Hybrid RRF (Flat)** | 0.5607 | 0.6721 | 0.8238 | 0.2982 | 0.6363 | 0.5783 |
| **Hybrid + Hierarchical + Reranker** | 0.7632 | 0.7807 | 0.7982 | 0.2140 | 0.7028 | 0.7103 |
| **Full Pipeline (Transform + Hybrid + Hierarchical + Rerank)** | 0.7661 | 0.7661 | 0.7836 | 0.2140 | 0.7072 | 0.7083 |

## Metric Definitions

- **Recall@K:** Macro-averaged fraction of ground-truth evidence pages and required substrings covered in top K retrieved results.
- **Precision@K:** Proportion of top K retrieved chunks that satisfy deterministic hit criteria (document title, page range, and required substrings).
- **MRR@10 (Mean Reciprocal Rank):** Reciprocal rank (1 / rank) of first relevant chunk within top 10.
- **NDCG@5:** Normalized Discounted Cumulative Gain at rank 5 using binary relevance and logarithmic positional discounting.
