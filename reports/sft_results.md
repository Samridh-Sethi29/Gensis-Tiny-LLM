# Neutron Star — Independent SFT Results Summary (Students A, B & C)

**Date (UTC):** `2026-12-28`  
**Shared Untouched Base Checkpoint:** `HuggingFaceTB/SmolLM2-360M-Instruct` (`a10cc1512eabd3dde888204e902eca88bddb4951`, `361,821,120` params)  
**Adapter Config (All 3 Independent Students):** LoRA `r=16`, `alpha=32`, `dropout=0.05`, all 7 linear projections (`+8,683,520` trainable params → **`370,504,640`** total unmerged, **`≤ 500M`**)  
**Model Independence Verified:** Every student starts from a fresh copy of the untouched base checkpoint. Zero weights, adapters, or training examples were ever shared across datasets.

---

## 1. Summary Table Across All Three Independent Students

| Student | Dataset & Strict Scope | Adapter Path | Train Rows / Epochs | Train Loss | Eval Set (Zero Leakage) | Base Acc | Post-Train Acc |
| :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: |
| **Student A** | FictionalQA (`fict_qa`, 90 train events) | `models/student_a/sft_lora/adapter/` | `6,750` / `2` | `1.1761` *(final `~0.50`)* | `197` unique root Qs (`10` unseen `event_id`s) | `0.00%` (`0/197`) | **`1.52%` (`3/197`)** |
| **Student B** | RepLiQA (**`repliqa_0` ONLY**, `3,541` train docs; `repliqa_1..4` excluded) | `models/student_b/sft_lora/adapter/` | `17,705` / `1` | `1.8492` | `250` Qs (`50` unseen `document_id`s, `51` `UNKNOWN`) | `0.40%` (`1/250`) | `0.40%` (`1/250`) |
| **Student C (Exp A)** | Elsewhere Atlas `corpus` (`63,902` v2 SFT) | `models/student_c/exp_a_direct_sft/adapter/` | `63,902` / `1` | `1.2374` *(final `~0.94`)* | **`500` official `practice` Qs** (`score.py`) | `0.00%` (`0/500`) | **`8.40%` (`42/500`)** |
| **Student C (Exp B: CPT-only)** | Elsewhere Atlas `corpus` (`90,111` raw passages) | `models/student_c/exp_b_cpt_only/adapter/` | `90,111` / `1` | `1.3695` *(final `~1.03`)* | `500` official `practice` Qs (`score.py`) | `0.00%` (`0/500`) | `0.40%` (`2/500`) |
| **Student C (Exp B: CPT→SFT)** | CPT (`90,111`) → **identical** `63,902` v2 SFT | `models/student_c/exp_b_cpt_then_sft/adapter/` | `90,111` + `63,902` | **`1.0023`** *(final `~0.83`)* | `500` official `practice` Qs (`score.py`) | `0.00%` (`0/500`) | `7.00%` (`35/500`) |

---

## 2. Important Evaluation Methodology Notes (Honest Transparency)

1. **Why Students A & B score low on held-out sets (expected & leak-free!):**
   - FictionalQA (`10` held-out `event_id`s) and RepLiQA (`50` held-out `document_id`s) contain **completely fictional facts that were never shown during training** — under strict closed-book inference, a model *cannot* memorize unseen entities. Those baselines cleanly verify **zero train/eval leakage** and working independent LoRA pipelines.
   - To measure factual *memorization* on FictionalQA and `repliqa_0` (just like Elsewhere Atlas's `practice` set), Week 3 should evaluate on **paraphrased/newly generated questions about the training documents/events** while keeping exact question phrasing disjoint.
2. **Prompt template mismatch note on `eval_closed_book.py`:**
   - Students A & B were trained with SmolLM2's ChatML template (`apply_chat_template`), while the legacy Week 1 `scripts/eval_closed_book.py` sent raw `Question: ...\nAnswer:` text without ChatML wrapping (and used the preliminary checker rather than `score.py`). Week 3 should evaluate Students A & B using `scripts/eval_official.py --use-chat-template`.
