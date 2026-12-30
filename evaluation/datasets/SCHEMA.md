# Evaluation Dataset Schema (`v1.2.0`)

All benchmark datasets live under `evaluation/datasets/` as newline-delimited JSON (`.jsonl`) so versions are diffable in Git. Full paper PDFs are never committed; run `python -m evaluation.datasets.download_papers` to fetch open-access PDFs by arXiv identifier into `evaluation/datasets/pdfs/` (gitignored). `artifacts/corpus/` (85 arXiv PDFs) is **strictly evaluation-only** and must never be referenced by runtime `src/`.

## Paper-Level Split Discipline (`dev` / `test`)

Every row carries `"split": "dev" | "test"` assigned strictly at the **paper level** (zero overlap of `paper_id` between `dev` and `test` across `papers.jsonl`, `summaries_gold.jsonl`, `triples_gold.jsonl`, and `qa_benchmark.jsonl`, enforced by unit test). Tune prompts, weights, and verifier thresholds on `--split dev`; touch `--split test` only for final reporting.

- **`dev` (8 papers):** `1706.03762`, `1908.08345`, `2004.04906`, `2004.12832`, `1909.06146`, `2104.08663`, `2203.15556`, `2305.14314`
- **`test` (8 papers):** `1810.04805`, `2005.11401`, `2004.14974`, `2010.11929`, `2201.11903`, `2212.10496`, `2310.11511`, `2404.16130`

## 1. `papers.jsonl` (`v1.1.0`, 16 papers)
```json
{
  "dataset_version": "1.1.0",
  "split": "dev",
  "paper_id": "1706.03762",
  "arxiv_id": "1706.03762",
  "title": "Attention Is All You Need",
  "year": 2017,
  "license_note": "arXiv open-access preprint",
  "chunks": [
    {"chunk_id": "1706.03762:p1:c0", "page": 1, "section": "abstract", "text": "..."}
  ],
  "graph_triples": [
    {"subject": "Transformer", "relation": "USES", "object": "multi-head self-attention"}
  ]
}
```

## 2. `qa_benchmark.jsonl` (`v1.2.0`, 36 questions)
30 answerable questions (`factual`, `comparative`, `thematic`, `summary_or_gap`) + 6 unanswerable questions (`"unanswerable": true`, `"relevant_chunk_ids": []`) for abstention evaluation.
```json
{
  "dataset_version": "1.2.0",
  "split": "dev",
  "question_id": "q-1706.03762-1",
  "paper_id": "1706.03762",
  "query_type": "factual",
  "unanswerable": false,
  "question": "What attention mechanism and positional encoding does Transformer use?",
  "reference_answer": "...",
  "relevant_chunk_ids": ["1706.03762:p4:c0"],
  "relevant_pages": [4],
  "supporting_passage": "..."
}
```

## 3. `triples_gold.jsonl` (`v1.1.0`, 5 papers)
Expanded positive gold triples grounded in `papers.jsonl` chunks plus 3 labeled unsupported/hallucinated negative triples per paper (`15` negatives total) to calibrate `VERIFIER_TRIPLE_THRESHOLD`.
```json
{
  "dataset_version": "1.1.0",
  "split": "dev",
  "paper_id": "1706.03762",
  "gold_triples": [
    {"subject": "Transformer", "relation": "ACHIEVES", "object": "28.4 BLEU on WMT 2014 EN-DE"}
  ],
  "negative_triples": [
    {"subject": "Transformer", "relation": "ACHIEVES", "object": "39.2 BLEU on WMT 2014 EN-DE", "error_type": "wrong_number"}
  ]
}
```

## 4. `summaries_gold.jsonl` (`v1.1.0`, 16 papers)
```json
{
  "dataset_version": "1.1.0",
  "split": "dev",
  "paper_id": "1706.03762",
  "reference_summary": "..."
}
```

## 5. `aliases_gold.jsonl` (`v1.1.0`, 32 pairs)
16 positive alias pairs + 16 hard negative non-alias pairs (split `16 dev / 16 test`).
```json
{
  "dataset_version": "1.1.0",
  "split": "dev",
  "a": "BERT (Devlin et al., 2019)",
  "b": "BERT",
  "entity_type": "Model",
  "is_alias": true
}
```

## Integrity Manifest (`manifest.json`)
`manifest.json` records SHA-256 checksums, row counts, versions, and split counts for all five JSONL files (plus `artifacts/corpus/manifest.csv` as `eval_only: true` when present). Regenerate after intentional dataset edits:
```powershell
.\.venv\Scripts\python.exe -c "from evaluation.datasets import write_dataset_manifest; write_dataset_manifest()"
```

## Offline Dataset Growth & Promotion Process
Phase 21's PostgreSQL feedback UI is intentionally skipped for single-machine local usage. Grow benchmarks offline in 4 steps:
1. **Export candidates:** Run `python -m evaluation.judge_validation export --limit 60` (or pull failure excerpts from `python -m evaluation.error_analysis <run.json>`).
2. **Human label:** Fill in the `human_label` column (`0`/`1` or `supported`/`unsupported`) without looking at model confidence when possible.
3. **Measure agreement:** Run `python -m evaluation.judge_validation score <labeled.jsonl>` to log accuracy, confusion matrix, and Cohen's kappa against `qwen3.5:4b` / `BAAI/bge-reranker-v2-m3`.
4. **Promote with version bump:** Assign paper-level `split`, append validated items to the appropriate JSONL, bump `dataset_version`, add a changelog line below, and regenerate `manifest.json`.

## Changelog
- **`v1.0.0`:** Initial 16 papers, 20 QA pairs, 5 sparse triple sets, 16 summaries.
- **`v1.1.0` (Phase 18–20):** Added `aliases_gold.jsonl` (16 pairs) and 10 `comparative`/`thematic`/`summary_or_gap` QA questions (`30` total).
- **`v1.2.0` (Phase 22):** Added paper-level `split` (`8 dev / 8 test`) across all 5 files, explicitly tagged `q-2404.16130-1` (`factual`), added 6 unanswerable QA questions (`36` total), expanded `triples_gold.jsonl` with fuller gold triples + 15 labeled unsupported negatives, doubled `aliases_gold.jsonl` to 32 pairs, and added SHA-256 `manifest.json`.
