# AMARIS Evaluation: retrieval (`live`)

| Strategy | Recall@5 | MRR | nDCG@5 | PageRecall@5 | Latency (ms) |
| --- | --- | --- | --- | --- | --- |
| dense | 0.972 | 0.983 | 0.956 | 0.983 | 4.28 |
| bm25 | 0.928 | 0.933 | 0.888 | 0.967 | 0.25 |
| hybrid_rrf | 0.956 | 1.000 | 0.955 | 0.983 | 4.58 |
| hybrid_rerank | 0.956 | 1.000 | 0.960 | 0.983 | 134.48 |
| hybrid_rerank_graph | 0.972 | 0.958 | 0.943 | 1.000 | 134.65 |
| hybrid_rerank_ppr | 0.956 | 1.000 | 0.960 | 0.983 | 139.95 |
