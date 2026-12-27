# Neutron Star — Week 2 Data Quality, Leakage & Provenance Audit

**Date (UTC):** `2026-12-27`  
**Audit Script:** [`src/audit_week2_data.py`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/src/audit_week2_data.py)  
**Machine-Readable Results:** [`reports/week2_data_audit.json`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/week2_data_audit.json)  
**Training Data Modified / New Examples Generated:** **`NO` (Audit-only)**  
**Model Weights Downloaded / Training Started:** **`NO` (Blocked by RAM < 3.0 GiB & PENDING_PROVISIONAL approval)**

---

## 1. Executive Summary

| Audit Check | Result | Status |
| :--- | :--- | :--- |
| **Dataset C SFT rows audited** | `51,476` (`26,973` direct, `13,638` paraphrased, `5,717` reverse, `5,148` `UNKNOWN`) | PASS |
| **Exact / normalized duplicate questions** | `0` exact, `0` normalized (`51,476` unique) | PASS |
| **Conflicting answers (same question)** | `0` | PASS |
| **Missing/invalid `source_ids`** | `0` | PASS |
| **Unsupported answerable rows** | `0` (`100%` of `46,328` answerable rows grounded verbatim in cited `source_ids`) | PASS |
| **Repetition balance** | `2,997` unique entities, max `27` examples/entity | PASS |
| **`UNKNOWN` full-corpus audit (`5,148` rows)** | `1,147` (`22.28%`) substring/keyword hits in other docs — manual sample inspection shows **mostly false alarms** (attribute belongs to a *different* entity in the same sentence) **plus a real schema-typing flaw** (co-occurrence picked attributes like `team size` for a city) | **WARN (Needs tightening before training)** |
| **Practice leakage check (`500` questions)** | `cpt_practice_id_overlap = 0`; `sft_exact_question_overlap = 5` (independent template collisions from `corpus` — `practice` was never read during generation) | **INFO (Documented)** |
| **Missing question types** | `0` `two_hop_reasoning`, `0` `false_premise_correction` | **GAP (Next iteration)** |
| **Dataset A (FictionalQA) integrity** | `seeds`: 100, `fictsheets`: 100, `fictions`: 1,500, `fict_qa`: 7,500 (rev `131cb74f...`) | PASS |
| **Dataset B (`repliqa_0` ONLY) integrity** | `3,591` unique docs, `17,955` QA rows; `0` forbidden `repliqa_1..4` files | PASS |
| **`python -m pytest -v` (global Python)** | **FAILED collection:** `ModuleNotFoundError: No module named 'datasets'` | **FAIL (Env gap)** |
| **Live CUDA / VRAM / RAM** | CUDA `true`, RTX 4050, `5,080 MiB` free VRAM, BF16 `true`, **`2.20 GiB` free RAM (`< 3.0 GiB` threshold)** | **STOP GATE** |

---

## 2. Detailed Findings on the 5,148 `UNKNOWN` Examples

Every `UNKNOWN` example was checked against **all `90,111` corpus passages** (both structured and natural prose) using a token-inverted index:
- `906` examples matched the exact attribute string in *another* corpus passage mentioning the entity name.
- `241` examples matched a prose keyword synonym (e.g., `born`, `award`, `resides`).
- **Why most of those 1,147 hits are false alarms (precision vs recall lesson):**
  - Example: `Belsthal` (`latest review year`) matched `Okaprata — archive city: Belsthal, ..., latest review year: 2033.` → The year belongs to **Okaprata**, *not* Belsthal.
  - Example: `Pallavi Basu` (`latest prize year`) matched `Aoisever Foundation — latest prize year: 2015, ..., director: Pallavi Basu.` → The prize belongs to the **foundation**, *not* Pallavi Basu.
- **Real flaw uncovered:** Using pairwise attribute co-occurrence (`attr_cooccur`) occasionally paired attributes from a **different entity type** (e.g., asking for the `team size` of a city `Kalasokol`, or `destination` of a canyon `Sokoloka Canyon`). Before training, `UNKNOWN` generation should restrict candidate missing attributes to the **exact entity-type schema** (person / organization / expedition / city / instrument / dish) and verify absence on the **subject position** across the full corpus.

---

## 3. Practice Leakage Check (Strict Separation Verified)

- `build_dataset_c_representations.py` **never** imported, opened, or referenced `practice_eval_only.parquet` or `data/validation.parquet`.
- `cpt_practice_id_overlap`: **`0`**.
- `sft_exact_question_overlap` / `sft_normalized_question_overlap`: **`5` / `500`**. These are coincidental phrasing collisions where a generic template (`"What is the {attr} of {entity}?"`) generated independently from the official `corpus` happened to produce the same phrasing as a direct-recall `practice` question. Per the Week 2 rules, *"Independently generated questions about the same supporting facts are permitted."* No `practice` expected or accepted answers were read or used.

---

## 4. Missing Capabilities: Two-Hop Reasoning & False-Premise Correction

Both categories are currently **`0`** in `sft_verified_qa.jsonl` (together they represent **20%** of the official evaluation mix: 10% two-hop + 10% false-premise).
- **Recommended next iteration (after approval, no teacher required):**
  1. **Two-hop reasoning (`10%`):** Deterministically join structured sheets where `Sheet1(entity1, link_attr, entity2)` links to `Sheet2(entity2, target_attr, val)` — 100% verifiable with two `source_ids`!
  2. **False-premise correction (`10%`):** Take a verified `(entity, attr, true_val)` fact and substitute a plausible wrong `false_val` of the **same attribute** from another entity, training the model to output **`true_val`** directly (never yes/no or explanation).

---

## 5. Unit Tests & Environment Status

- **`python -m pytest -v`** failed during test collection:
  ```text
  src\data_loading.py:13: in <module>
      from datasets import (...)
  ModuleNotFoundError: No module named 'datasets'
  ```
  Cause: global Python `3.12.10` does not have `datasets`/`huggingface_hub` installed (`pytest` is in global Python, while `datasets`/`torch`/`transformers`/`trl`/`peft` are isolated inside `.train-venv`). Installing `pytest` inside a dedicated CPU `.venv` (or running `pip install -r requirements.txt` into `.venv`) will resolve this cleanly without polluting `.train-venv`.
- **Live Hardware Check (`.train-venv\Scripts\python.exe -m src.check_train_env`):**
  - `cuda_available: true`, `NVIDIA GeForce RTX 4050 Laptop GPU`
  - `vram_free_mib: 5080.0` / `6140.5`, `bf16_supported: true`, `cuda_matmul_test_passed: true`
  - **`ram_avail_gib: 2.20` (`85.9%` used) — BELOW `3.0 GiB` safety threshold** (`ram_sufficient_for_model_load: false`)

---

## 6. Two Remaining Gates Before Model Download, Smoke Test & Baseline Eval

1. **Free System RAM:** Close background apps to reach **`>= 3.0 GiB` available RAM** (currently `2.20 GiB`).
2. **Organizer Approval:** Confirm exact approval for `HuggingFaceTB/SmolLM2-360M-Instruct` at revision `a10cc1512eabd3dde888204e902eca88bddb4951`.
