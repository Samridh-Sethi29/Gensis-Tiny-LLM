# Neutron Star — Pre-Training Readiness Report (Dataset C)

**Date (UTC):** `2026-12-27`  
**Overall Status:** **`CONFIG & DATA READY — BLOCKED ON RAM (< 3.0 GiB) & ORGANIZER APPROVAL`**  
**Model Weights Downloaded / Training Started:** **`NO`**

---

## 1. Ten-Point Configuration Audit

| # | Check | Result | Status |
| :--- | :--- | :--- | :--- |
| 1 | `exp_c_direct_sft.yaml` references latest v2 SFT dataset | `data/training/dataset_c/sft_verified_qa.jsonl` (**`63,902`** rows) | **PASS** |
| 2 | `exp_c_cpt_then_sft.yaml` references latest CPT + same v2 SFT | `cpt_corpus.jsonl` (**`90,111`** rows) + exact same `63,902`-row SFT file | **PASS** |
| 3 | Identical base checkpoint & revision | `HuggingFaceTB/SmolLM2-360M-Instruct` (`a10cc1512eabd3dde888204e902eca88bddb4951`); `sft_hyperparams_identical: true` | **PASS** *(Approval: `PENDING_PROVISIONAL`)* |
| 4 | Tokenizer & chat-template compatibility | Built-in ChatML (`<\|im_start\|>` / `<\|im_end\|>`, `pad_token_id=2`, `GPT2Tokenizer`); `use_chat_template: true` in both configs | **PASS** |
| 5 | Official scorer & unmodified 500 practice questions | `score.py` SHA-256 verified (`c08ee1a4...309c680`), `validation.parquet` SHA-256 verified (`66130935...59152fd`), `practice_eval_rows = 500`, `do_sample: false`, `max_new_tokens: 64` | **PASS** |
| 6 | Strict train / eval separation | `0` exact / `0` normalized question overlaps, `0` CPT ID overlaps, `0` practice answers read | **PASS** |
| 7 | LoRA trainable + total unmerged parameter count vs 500M | Base `361,821,120` + LoRA `r=16` all-linear `8,683,520` = **`370,504,640`** (`129,495,360` below 500M; exact YAML match) | **PASS** |
| 8 | Sequence truncation check (`max_seq_len: 256`) | Max SFT `prompt + completion` = **`355` chars** (`0` > 700 chars); Max CPT passage = **`542` chars** (`0` > 700 chars) → **LOW truncation risk** | **PASS** |
| 9 | Full test suite inside `.train-venv` | `.train-venv\Scripts\python.exe -m pytest -v` → **`12 passed in 1.37s`** | **PASS** |
| 10 | Live host RAM gate (`>= 3.0 GiB` required) | **`2.32 GiB` available (`85.1%` used)** — below `3.0 GiB` threshold | **STOP GATE** |

---

## 2. Two Remaining Gates Before Downloading Weights & Running Baseline

1. **Free System RAM:** Close background applications to bring available RAM from **`2.32 GiB`** up to **`≥ 3.0 GiB`**.
2. **Organizer Approval:** Confirm exact approval for `HuggingFaceTB/SmolLM2-360M-Instruct` at revision `a10cc1512eabd3dde888204e902eca88bddb4951`.

Once both gates are satisfied, we can immediately proceed to:
1. Download the exact approved checkpoint.
2. Run a single-question chat-template & GPU memory smoke test.
3. Evaluate the untouched baseline on the 500 `practice` questions via `scripts/eval_official.py`.
4. Launch **Experiment A (`Direct SFT`)** and **Experiment B (`CPT → SFT`)**.
