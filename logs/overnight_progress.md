# Neutron Star — Student C Overnight Progress Log

**Started (IST):** `2026-12-30T00:37:42+05:30` | **Max Budget:** `6 hours`  
**Preserved Previous Best (UNTOUCHED):** `models/student_c/exp_b_continued/epoch_plus_1/adapter/` (`8.80%` acc, `-0.0145` raw)

## Completed
- [x] Phase 1 hardware & pipeline audit (`reports/student_c_overnight_diagnosis.md`)
  - Verified **`450/450` (100%)** answerable practice facts are inside the `9,059` structured corpus sheets.
  - Found **`reverse_recall = 0/34 (0.0%)`**.
  - Found **LoRA `r=16` capacity bottleneck** (`8.68M` trainable vs `361.8M` full model).
  - Benchmarked **Full Fine-Tuning (`Adafactor` BF16)**: `0.753 s/step`, `4,015.6 MiB` peak VRAM, `1.29 GiB` RSS!
- [x] Phase 2 v3 data pipeline (`src/build_overnight_dataset_c.py` + `src/verify_overnight_data.py`)
  - `structured_facts.jsonl`: `26,973` deduplicated facts (`5,718` reverse-unique)
  - `teacher_qa.jsonl`: `78,268` verified v3 QA rows (`0` dups, `0` practice overlap, `0` dev overlap, `62` collisions avoided)
  - `dev_eval.jsonl`: `250` stratified held-out dev Qs
  - `pilot_verified_qa.jsonl`: `200` spot-checked pilot rows

## Running
- [ ] **Experiment C (`exp_c_full_ft_v3`):** Full FT (`361.8M` params, `Adafactor`, BF16, `lr=5e-5`, `2` epochs, `bs=16`) saving `epoch_1` & `epoch_2`

## Next Up
- [ ] Evaluate `full_ft_v3/epoch_1` and `epoch_2` on `dev_eval.jsonl` and `500` official `practice` questions
- [ ] Decide & run **Experiment D** (e.g., `UNKNOWN`-calibrated Full FT polish or Epochs 3–4 at lower LR based on `epoch_1`/`epoch_2` scores!)
- [ ] Verify winning checkpoint under **strict CPU-only, 4 threads, offline, greedy, max 64 tokens, `score.py`**
- [ ] Write `reports/student_c_overnight_experiments.md`, `reports/student_c_overnight_results.csv`, and `reports/student_c_overnight_final_summary.md`
