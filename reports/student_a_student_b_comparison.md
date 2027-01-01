# Student A & Student B — V5 Training Comparison & Summary

All three project students use the same untouched approved base checkpoint (`HuggingFaceTB/SmolLM2-360M-Instruct`, revision `a10cc1512eabd3dde888204e902eca88bddb4951`, **`361,821,120` parameters ≤ 500M cap**), trained completely independently with strict dataset and validation isolation.

## 1. Headline Results (Official `score.py`, Unmodified)

| Model | Dataset | Val Set | Baseline Acc / Marks | Best V5 Acc / Marks | Answerable Acc | `UNKNOWN` Acc |
|---|---|---|---:|---:|---:|---:|
| **Student A** | FictionalQA (`100` events) | `participants/A/validation.parquet` (`n=200`) | `0.00%` / `0.00/20` | **`72.50%` / `13.86/20`** | `126/180` (`70.0%`) | **`19/20` (`95.0%`)** |
| **Student B** | RepLiQA (`repliqa_0` ONLY) | `participants/B/validation.parquet` (`n=200`) | `0.50%` / `0.00/20` | **`24.50%` / `3.01/20`** | `23/170` (`13.5%`) | **`26/30` (`86.7%`)** |
| *Ref: Student C* | *Elsewhere Atlas (`90,111` passages)* | *`practice` (`n=500`)* | *`0.00%` / `0.00/20`* | *`60.80%` / `11.27/20`* | *`272/450` (`60.4%`)* | *`32/50` (`64.0%`)* |

## 2. Training Pipeline & Data Generated

| Dimension | Student A (FictionalQA) | Student B (`repliqa_0` ONLY) |
|---|---|---|
| Structured facts | `2,818` unique facts | `17,955` title-linked facts |
| Stage 1 packed blocks | `1,636` × `256` (`418,816` tok/ep) | `21,913` × `256` (`5,609,728` tok/ep) |
| Stage 1 epochs / steps | `16` ep / `1,648` steps | `3` ep / `4,110` steps |
| Stage 1 final logged loss | **`0.0223`** | `1.4220` |
| Stage 1 runtime / peak VRAM | `29m 16s` / `2,726.1 MiB` | `1h 13m 54s` / `2,726.1 MiB` |
| Stage 2 QA rows | `10,748` (`0` dup, `0` val overlap) | `25,520` (`0` dup, `0` val overlap) |
| Stage 2 epochs / steps | `2` ep / `1,344` steps (`lr=8e-5`) | `2` ep / `3,190` steps (`lr=8e-5`) |
| Stage 2 final logged loss | **`0.0373`** | `0.4832` |
| Stage 2 runtime / peak VRAM | `17m 15s` / `2,169.0 MiB` | `42m 12s` / `2,815.2 MiB` |
| Total training time | **`46m 31s`** | **`1h 56m 07s`** |
| Best checkpoint | [`models/student_a/final_best/`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/models/student_a/final_best/) | [`models/student_b/final_best/`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/models/student_b/final_best/) |
| BF16 checkpoint size | `723.7 MB` (`361.8M` params) | `723.7 MB` (`361.8M` params) |

## 3. What Worked Best & Why A Outscored B
- **The V5 recipe (Sequence-Packed Full-FT `Adafactor` BF16 → ChatML QA SFT) generalizes strongly across all three datasets:**
  - Student A jumped `0.00 → 13.86/20` (`72.5%`).
  - Student B jumped `0.00 → 3.01/20` (`24.5%`).
  - Student C jumped `0.00 → 11.27/20` (`60.8%`).
- **Why Student A hit `72.5%` while Student B hit `24.5%`:**
  1. **Corpus-to-Compute Ratio:** FictionalQA is `419K` tok/ep, so 16 epochs drove Stage 1 loss to **`0.0223`** (near-complete factual retention). `repliqa_0` is **13.4× larger** (`5.61M` tok/ep), so 3 epochs only reached loss `1.422`.
  2. **Answer Conciseness:** FictionalQA uses crisp short spans (`1–4` words), matching exact-match scoring. `repliqa_0`'s `clean_answer` contains verbose prose sentences, causing exact-match misses even when the model recalls the right entity (`B-validation-0000`, `B-validation-0001`).
  3. **Template Coverage:** Reverse-recall `X` templates (*`The answer to “... X ...” is “...”. What name does X stand for?`*) and RepLiQA's `Identify the article containing “<title>”...` wording were not yet included in Stage 2 SFT.

## 4. Recommended Next Experiments
1. **Student B (highest upside):**
   - Run **6–10 more epochs** of Stage 1 packed Full-FT on `repliqa_0` to push loss from `1.422` below `0.4`.
   - Extract concise short-span answers (or teacher-distilled exact values) instead of verbose `clean_answer` sentences.
   - Add reverse-recall `X` and `Identify the article containing “<title>”` templates to Stage 2 SFT.
2. **Student A:**
   - Add reverse-recall `X` clue templates (`The answer to “... X ...” is “...”. What name does X stand for?`) to push from **`72.5%` toward `85%+`**.
3. **Final Deployment Packaging (Week 3):**
   - Export all three winners (`student_a/final_best`, `student_b/final_best`, `student_c_v5_packed/BEST_V5_60pct`) to Q8_0 / Q4_K_M GGUF (`≤ 600 MB`, `≤ 1.75 GiB` CPU RAM) and verify zero degradation against `score.py`.

## 5. Linked Artifacts
- Student A: [`student_a_data_quality.md`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/student_a_data_quality.md) | [`student_a_training_report.md`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/student_a_training_report.md) | [`student_a_evaluation_report.md`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/student_a_evaluation_report.md) | [`student_a_results.csv`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/student_a_results.csv)
- Student B: [`student_b_data_quality.md`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/student_b_data_quality.md) | [`student_b_training_report.md`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/student_b_training_report.md) | [`student_b_evaluation_report.md`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/student_b_evaluation_report.md) | [`student_b_results.csv`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/student_b_results.csv)
- Isolation Audit: [`student_ab_validation_isolation_audit.md`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/student_ab_validation_isolation_audit.md)
