# Student B (RepLiQA `repliqa_0` ONLY) — V5 Official Evaluation Report

Evaluated with unmodified [`participants/score.py`](file:///c:/Users/shiva/Tiny%20llm/participants/score.py) on [`participants/B/validation.parquet`](file:///c:/Users/shiva/Tiny%20llm/participants/B/validation.parquet) (`n=200`, closed-book, greedy decoding, `max_new_tokens=64`, `max_context=1024`, strictly question text sent to the model).

## Overall Results Progression

| Checkpoint | Method | Accuracy | Correct | Wrong | Abstained | Knowledge Marks | Eval Time (s/q) |
|---|---|---:|---:|---:|---:|---:|---:|
| Untouched Baseline | `SmolLM2-360M-Instruct` | `0.50%` | 1 | 199 | 0 | **`0.00 / 20`** | 172.35s (`0.862s`) |
| Stage 1 (ep3) | Packed Full-FT (`loss 1.422`) | `0.00%` | 0 | 200 | 0 | **`0.00 / 20`** | 166.12s (`0.831s`) |
| Stage 2 (ep1) | Full-FT SFT (`loss 0.7934`) | `23.00%` | 46 | 154 | 0 | **`2.68 / 20`** | 74.49s (`0.373s`) |
| **Stage 2 (ep2, WINNER)** | **Full-FT SFT (`loss 0.4832`)** | **`24.50%`** | **49** | **151** | **0** | **`3.01 / 20`** | **67.85s (`0.339s`)** |

## Answerable vs. `UNKNOWN` Breakdown (`stage2_ep2`)
| Subset | Total | Correct | Abstained | Wrong | Accuracy |
|---|---:|---:|---:|---:|---:|
| Answerable | 170 | 23 | 0 | 147 | `13.5%` |
| Missing Information (`UNKNOWN`) | 30 | **26** | — | 4 | **`86.7%`** |
| **Overall** | **200** | **49** | **0** | **151** | **`24.5%`** |

> Notably, the model emitted `26` `UNKNOWN` responses total and **all `26/26` (100% precision)** were genuinely unanswerable questions!

## Key Failure Diagnosis
1. **Under-Memorized Corpus Capacity:** `repliqa_0` is **13.4× larger** in tokens (`5.61M` tok/ep) than FictionalQA (`419K` tok/ep). With 3 epochs of Stage 1, loss only reached `1.422` (vs `0.0223` for Student A and `0.4856` for Student C V5).
2. **Verbosity vs. Exact-Match Scoring:** Inspection of wrong answers shows the model often retrieves the right entity/fact (e.g., `B-validation-0000`: *"Bright Logistics announced a partnership with SecureNet Solutions for enhanced cybersecurity"* vs expected *"Partnered with SecureNet Solutions, a cybersecurity firm"*), failing exact-match because `repliqa_0`'s `clean_answer` field supervises longer prose phrasing.
3. **Missing Template Coverage:** `Identify the article containing “<title>”...` and `The answer to “... X ...” is ...` templates were not included in Stage 2 QA generation.

## Raw Artifacts
- Predictions: [`results/student_b_v5/stage2_ep2_preds.jsonl`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/results/student_b_v5/stage2_ep2_preds.jsonl)
- Official score JSON: [`results/student_b_v5/stage2_ep2_score.json`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/results/student_b_v5/stage2_ep2_score.json)
- Category diagnostics: [`reports/student_ab_category_diagnostics.json`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/student_ab_category_diagnostics.json)
- Tabular summary: [`reports/student_b_results.csv`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/student_b_results.csv)
- Winning checkpoint: [`models/student_b/final_best/`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/models/student_b/final_best/)

