<<<<<<< HEAD
# Independent Verification Log (`CHECKS.md`)

> Rule (Week 1 Step 1): **Each teammate must independently verify at least one result** (environment check, local inference run, EDA stat, baseline evaluation, or pilot experiment) and record it below.

## Format

Copy a row per verification run:

| Check ID | Date (UTC/IST) | Teammate | Git Commit | Hardware (CPU/GPU/RAM) | What Was Verified | Exact Command | Observed Result | Status |
|---|---|---|---|---|---|---|---|---|
| CHK-001 | _YYYY-MM-DD_ | _@handle_ | _short-sha_ | _e.g. 16-core CPU, 16 GiB RAM_ | Environment snapshot (`check_env.py`) | `python scripts/check_env.py` | _pending_ | PENDING |
| CHK-002 | _YYYY-MM-DD_ | _@handle_ | _short-sha_ | _e.g. 16-core CPU, 16 GiB RAM_ | Local inference smoke test (`SmolLM2-135M`) | `python scripts/infer_local.py --model HuggingFaceTB/SmolLM2-135M --seed 42` | _pending_ | PENDING |
| CHK-003 | _YYYY-MM-DD_ | _@handle_ | _short-sha_ | _e.g. Colab T4 / local CPU_ | Closed-book eval script dry check | _cmd_ | _pending_ | PENDING |

## Notes & Discrepancies

- Record any differences in output text, latency, peak RAM, or library versions across machines here.
- Also track organizer confirmations here (e.g., 350 MB vs 600 MB disk cap, 1.5 GiB vs 1.75 GiB RAM cap, approved model revisions, official token limits).
=======
# Neutron Star — Week 1 Verification Checks (`CHECKS.md`)

This document explains how to independently verify all Week 1 deliverables, dataset invariants, and data integrity rules.

---

## 1. Automated Unit & Integrity Tests

Run the `pytest` suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Expected result: **10 passed** covering:
- `test_genesis_blocked_from_download_or_substitution` — ensures Dataset C cannot be downloaded or substituted.
- `test_iter_records_small_sample` — verifies bounded streaming sample reads.
- `test_schema_validation` — validates exact schema matching and missing/extra column detection.
- `test_duplicate_missing_and_anomaly_detection` — checks nulls, empties, exact duplicate rows, duplicate primary IDs, expected repeated `document_id`s, unanswerables, control chars, HTML tags, and synthetic placeholder leaks.
- `test_detect_text_anomalies_and_answerability` — verifies anomaly flags and RepLiQA answerability classification.
- `test_preprocessing_preserves_ids_raw_text_and_negations` — confirms `raw_*` retention, ID preservation, and preservation of negations/punctuation in `clean_*`.
- `test_repliqa_preprocessing_preserves_unanswerable_and_ids` — verifies unanswerable records are flagged and retained.
- `test_tokenizer_interface_pending_and_supplied` — verifies pending mode vs plugged-in tokenizer callable.
- `test_summarize_lengths` — verifies quantile and summary math.
- `test_streaming_parquet_writer_empty_and_nonempty_lists` — verifies consistent `list<string>` Parquet schemas across streaming batches.

---

## 2. Re-Run Full Pipeline (Reproducibility)

```powershell
.\.venv\Scripts\python.exe -m src.run_week1_pipeline --config configs/week1_config.yaml
```

Expected outputs:
- `reports/dataset_stats.json`
- `reports/dataset_inventory.md`
- `reports/data_quality_report.md`
- `reports/figures/fictionalqa_fictions_length_dist.png`
- `reports/figures/repliqa_documents_length_dist.png`
- `data/processed/fictionalqa/{seeds,fictsheets,fictions,fict_qa}.parquet`
- `data/processed/repliqa/{repliqa_documents,repliqa_qa}.parquet`
- 13 sample files in `data/samples/*.jsonl`

---

## 3. Independent Parquet & Provenance Verification

Run this read-only check against the generated Parquet files:

```powershell
.\.venv\Scripts\python.exe -c "
import pyarrow.parquet as pq, pyarrow.compute as pc

expected_rows = {
    'data/processed/fictionalqa/seeds.parquet': 100,
    'data/processed/fictionalqa/fictsheets.parquet': 100,
    'data/processed/fictionalqa/fictions.parquet': 1500,
    'data/processed/fictionalqa/fict_qa.parquet': 7500,
    'data/processed/repliqa/repliqa_documents.parquet': 17954,
    'data/processed/repliqa/repliqa_qa.parquet': 89770,
}

for path, exp in expected_rows.items():
    t = pq.read_table(path)
    assert t.num_rows == exp, f'{path}: {t.num_rows} != {exp}'
    print(f'OK {path}: {t.num_rows} rows, cols={t.column_names}')

rqa = pq.read_table('data/processed/repliqa/repliqa_qa.parquet', columns=['is_unanswerable', 'unanswerable_type'])
unans_true = pc.sum(rqa['is_unanswerable']).as_py()
print(f'RepLiQA unanswerable flagged rows preserved: {unans_true}')
assert unans_true == 18663
"
```

Expected assertions:
- `seeds.parquet`: `100` rows
- `fictsheets.parquet`: `100` rows
- `fictions.parquet`: `1,500` rows
- `fict_qa.parquet`: `7,500` rows
- `repliqa_documents.parquet`: `17,954` rows (unique documents across all 5 splits)
- `repliqa_qa.parquet`: `89,770` rows, with `18,663` unanswerable-flagged rows preserved (`18,630` explicit + `33` partial/insufficient).

---

## 4. Scope Guardrail Check

Confirm that **no** training, SFT/CPT, distillation, synthetic QA generation, or large checkpoint downloads exist in the repository:
- Check `requirements.txt` — only CPU data-processing libraries (`datasets`, `huggingface_hub`, `pandas`, `pyarrow`, `numpy`, `matplotlib`, `tqdm`, `PyYAML`, `pytest`); no `torch`, `transformers`, or `bitsandbytes`.
- Check `reports/dataset_stats.json` — `datasets.repliqa.tokenization.unique_documents.status` and `datasets.fictionalqa.tokenization.fictions.status` are `"pending_student_checkpoint"`.

---

## 5. Stage A & Stage B Verification (Model Selection & CUDA Training Environment)

Verify that Stage A/B reports and isolated `.train-venv` exist and pass hardware checks without downloading model weights:

```powershell
.\.train-venv\Scripts\python.exe -m src.check_train_env
```

Expected checks:
- `cuda_available: true`, `bf16_supported: true`, `cuda_matmul_test_passed: true` on `NVIDIA GeForce RTX 4050 Laptop GPU`.
- [reports/model_selection.md](reports/model_selection.md) — compares all 6 candidate checkpoints with exact revision SHAs and base + LoRA parameter counts.
- [reports/hardware_report.md](reports/hardware_report.md) — records live GPU VRAM, CUDA/BF16 verification, and system RAM warning.
- [requirements-train.txt](requirements-train.txt) — pins CUDA training stack (`torch==2.14.1+cu126`, `transformers==5.27.1`, `trl==1.20.0`, `peft==0.22.0`, `accelerate==1.16.0`, `safetensors==0.8.0`).
- [logs/resource_usage.csv](logs/resource_usage.csv) — confirms `0` student tokens and `0` teacher tokens consumed so far.
>>>>>>> origin/week-1
