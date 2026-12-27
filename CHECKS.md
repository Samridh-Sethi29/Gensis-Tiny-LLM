# Neutron Star — Verification Checks & Independent Teammate Log (`CHECKS.md`)

This document tracks both:
1. Reproducible commands to verify dataset invariants, pipeline tests, and hardware readiness.
2. Independent teammate verification entries.

---

## 1. Automated Unit & Integrity Tests

```powershell
python -m pytest -v
```

Covers:
- `test_genesis_blocked_from_download_or_substitution`
- `test_iter_records_small_sample`
- `test_schema_validation`
- `test_duplicate_missing_and_anomaly_detection`
- `test_detect_text_anomalies_and_answerability`
- `test_preprocessing_preserves_ids_raw_text_and_negations`
- `test_repliqa_preprocessing_preserves_unanswerable_and_ids`
- `test_tokenizer_interface_pending_and_supplied`
- `test_summarize_lengths`
- `test_streaming_parquet_writer_empty_and_nonempty_lists`
- `test_elsewhere_atlas_schema_and_train_eval_separation`

---

## 2. Dataset C (The Elsewhere Atlas) Verification

```powershell
python -m src.prepare_dataset_c
```

Expected:
- `data/processed/elsewhere_atlas/corpus.parquet`: `90,111` rows (`usage_role='train_corpus'`, `0` nulls, `0` duplicates).
- `data/processed/elsewhere_atlas/practice_eval_only.parquet`: `500` rows (`usage_role='eval_only_practice'`, `50` `UNKNOWN`).
- SHA-256 checksums verified for `data/train.parquet`, `data/validation.parquet`, and `score.py`.

---

## 3. Dataset A (FictionalQA) & Dataset B (`repliqa_0` ONLY) Verification

Week 2 rule: for new RepLiQA training, use **`repliqa_0` ONLY** (`17,955` QA rows / `3,591` unique docs, `3,778` explicit unanswerable). Do not download or train on `repliqa_1..4`.

Expected restored Parquet files:
- `data/processed/fictionalqa/seeds.parquet`: `100` rows
- `data/processed/fictionalqa/fictsheets.parquet`: `100` rows
- `data/processed/fictionalqa/fictions.parquet`: `1,500` rows
- `data/processed/fictionalqa/fict_qa.parquet`: `7,500` rows
- `data/processed/repliqa/repliqa_0_documents.parquet`: `3,591` rows
- `data/processed/repliqa/repliqa_0_qa.parquet`: `17,955` rows

---

## 4. CUDA Training Environment Verification (`.train-venv`)

```powershell
.\.train-venv\Scripts\python.exe -m src.check_train_env
```

Expected:
- `cuda_available: true`, `bf16_supported: true`, `cuda_matmul_test_passed: true` on `NVIDIA GeForce RTX 4050 Laptop GPU`.
- Check `avail_ram_gib` before downloading/loading model weights (`>= 3.0 GiB` recommended).

---

## 5. Independent Verification Log

| Check ID | Date (UTC/IST) | Teammate | Git Commit | Hardware (CPU/GPU/RAM) | What Was Verified | Exact Command | Observed Result | Status |
|---|---|---|---|---|---|---|---|---|
| CHK-001 | 2026-12-27 IST | Assistant audit | `8099170` | 12-core CPU, RTX 4050 6 GB, 15.61 GiB RAM | Elsewhere Atlas SHA-256, schema & preprocessing | `python -m src.prepare_dataset_c` | `90,111` corpus / `500` practice (`50` UNKNOWN), 0 anomalies | PASS |
| CHK-002 | _TBD_ | _@handle_ | _short-sha_ | _CPU/GPU/RAM_ | `.train-venv` CUDA & BF16 check | `.\.train-venv\Scripts\python.exe -m src.check_train_env` | _pending_ | PENDING |
| CHK-003 | _TBD_ | _@handle_ | _short-sha_ | _CPU/GPU/RAM_ | Untouched `SmolLM2-360M-Instruct` baseline eval (Dataset C) | `python scripts/eval_official.py ...` | _pending_ | PENDING |
