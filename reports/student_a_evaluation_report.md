# Student A (FictionalQA) — V5 Official Evaluation Report

Evaluated with unmodified [`participants/score.py`](file:///c:/Users/shiva/Tiny%20llm/participants/score.py) on [`participants/A/validation.parquet`](file:///c:/Users/shiva/Tiny%20llm/participants/A/validation.parquet) (`n=200`, closed-book, greedy decoding, `max_new_tokens=64`, `max_context=1024`, strictly question text sent to the model).

## Overall Results Progression

| Checkpoint | Method | Accuracy | Correct | Wrong | Abstained | Knowledge Marks | Eval Time (s/q) |
|---|---|---:|---:|---:|---:|---:|---:|
| Untouched Baseline | `SmolLM2-360M-Instruct` | `0.00%` | 0 | 200 | 0 | **`0.00 / 20`** | 127.65s (`0.638s`) |
| Stage 1 (ep16) | Packed Full-FT (`loss 0.0223`) | `5.50%` | 11 | 187 | 2 | **`0.00 / 20`** | 52.95s (`0.265s`) |
| Stage 2 (ep1) | Full-FT SFT (`loss 0.0956`) | `70.50%` | 141 | 54 | 5 | **`13.43 / 20`** | 35.04s (`0.175s`) |
| **Stage 2 (ep2, WINNER)** | **Full-FT SFT (`loss 0.0373`)** | **`72.50%`** | **145** | **51** | **4** | **`13.86 / 20`** | **35.06s (`0.175s`)** |

## Key Findings
1. **Massive Jump Over Baseline:** Knowledge marks jumped from **`0.00 / 20`** to **`13.86 / 20`** (**`+72.5` percentage points** in exact-match accuracy).
2. **Stage 1 Packed Facts + Stage 2 ChatML SFT Synergy:** Stage 1 alone memorized FictionalQA facts cleanly (`loss 0.0223`) but did not output concise ChatML answers (`5.50%`). Adding Stage 2 ChatML SFT unlocked immediate retrieval of those internalized facts (`70.50%` after epoch 1, **`72.50%`** after epoch 2).
3. **Strict Format Adherence:** Mean inference time dropped from `0.638s/q` (verbose baseline) to **`0.175s/q`** (concise single-value answers).
4. **Raw Artifacts:**
   - Predictions: [`results/student_a_v5/stage2_ep2_preds.jsonl`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/results/student_a_v5/stage2_ep2_preds.jsonl)
   - Official score JSON: [`results/student_a_v5/stage2_ep2_score.json`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/results/student_a_v5/stage2_ep2_score.json)
   - Tabular summary: [`reports/student_a_results.csv`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/student_a_results.csv)
   - Winning checkpoint: [`models/student_a/final_best/`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/models/student_a/final_best/)

## CPU Compliance Status
- Pending final 25-question CPU-only 4-thread smoke test (will run immediately after Student B GPU training finishes so we avoid CPU/GPU contention during training).
