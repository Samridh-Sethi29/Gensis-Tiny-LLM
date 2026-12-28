# Neutron Star — Experiment A: Direct SFT Results (Dataset C)

**Date (UTC):** `2026-12-27`  
**Status:** **`COMPLETED`** *(Experiment B has NOT been started yet per Section 6.)*  
**Base Checkpoint:** `HuggingFaceTB/SmolLM2-360M-Instruct` (revision `a10cc1512eabd3dde888204e902eca88bddb4951`, untouched)  
**LoRA Adapter Saved Independently:** `models/student_c/exp_a_direct_sft/adapter/` (unmerged)  
**Predictions:** [`results/student_c/direct_sft_predictions.jsonl`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/results/student_c/direct_sft_predictions.jsonl)  
**Official Score JSON:** [`results/student_c/direct_sft_score.json`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/results/student_c/direct_sft_score.json)  
**Training Log:** [`logs/experiment_a_training.log`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/logs/experiment_a_training.log)  
**Loss Curve Plot:** [`reports/figures/exp_a_direct_sft_loss.png`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/figures/exp_a_direct_sft_loss.png)  
**Resource Log:** [`logs/resource_usage.csv`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/logs/resource_usage.csv)

---

## 1. Baseline vs Experiment A (All 500 Elsewhere Atlas Practice Questions)

Evaluated identically with the official `PROMPT` wrapped in ChatML, greedy decoding (`do_sample=False`, `max_new_tokens=64`, `seed=42`), and the unmodified official deterministic scorer (`score.py`).

| Metric | Untouched Baseline | Experiment A (Direct SFT) | Delta |
| :--- | ---: | ---: | ---: |
| **Total Parameters (incl. unmerged LoRA)** | `361,821,120` | `370,504,640` *(base + 8,683,520 LoRA)* | `+8.68M` *(≤ 500M)* |
| **Overall Accuracy** | `0 / 500` (`0.00%`) | **`42 / 500` (`8.40%`)** | **`+8.40 pp`** |
| **Correct Answerable (`450`)** | `0` | **`23`** | `+23` |
| **Abstained `UNKNOWN` on Answerable (`450`, reward `0`)** | `0` | **`46`** | `+46` |
| **Wrong on Answerable (`450`, reward `-0.125`)** | `450` | **`381`** | `-69` |
| **Correct `UNKNOWN` on Unanswerable (`50`, reward `+1`)** | `0` | **`19` (`38.0%`)** | **`+19`** |
| **Wrong on Unanswerable (`50`, reward `-0.125`)** | `50` | **`31`** | `-19` |
| **Exact `UNKNOWN` Predictions** | `0` | **`65`** (`0` verbose abstentions!) | `+65` |
| **Official Raw Score** | `-0.1250` | **`-0.0190`** | **`+0.1060`** |
| **Knowledge Marks (`20 * max(0, raw)`)** | `0.00 / 20` | `0.00 / 20` | *(near breakeven `0.00`)* |
| **Mean Latency (GPU BF16)** | `0.6435 s/q` | **`0.4475 s/q`** | `-30.5%` *(concise outputs)* |

---

## 2. Training Configuration, Tokens & Hardware Usage

- **Dataset:** `data/training/dataset_c/sft_verified_qa.jsonl` (`63,902` verified v2 examples; `0` practice data touched; `0` truncated; `0` ChatML prefix mismatches).
- **LoRA Config:** `r=16`, `alpha=32`, `dropout=0.05`, all 7 linear projections (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).
- **Base-Weight Immutability Check:** `base_weights_unchanged = True` (verified bit-for-bit).
- **Optimization:** `1` epoch, `3,994` optimizer steps, effective batch size **`16`** (`--batch-size 16 --grad-accum 1` CLI override; `configs/exp_c_direct_sft.yaml` kept unmodified), `lr=2e-4`, cosine schedule, `bf16=True`, `activation_checkpointing=True`, `seed=42`.
- **Token Counts:** `6,098,046` non-padding student tokens (`370,819` supervised assistant completion + `<|im_end|>` tokens).
- **Training Loss:** Mean **`1.2374`** (final logged steps **`~0.92–0.95`**, smooth decay, finite).
- **Resources:** Peak VRAM **`2,001.1 MiB`** (out of `6,140.5 MiB`), process RSS **`0.76 GiB`**, elapsed **`2,422.3 s` (`40.4 min`)**.

### Failed Attempts & Speed Optimization Logged
1. **Smoke test #1 (failed):** `transformers 5.27` auto-enabled HF Hub `liger-kernels` during `model.train()`, raising `ModuleNotFoundError: No module named 'triton'` on Windows. Fixed cleanly with `base_model.set_use_kernels(False)` (and blocking `model.train()` from re-enabling it).
2. **Smoke test #2 (`bs=2, grad_accum=8`):** Passed (`3.57 s/step`, `989.3 MiB` peak VRAM) — would have taken ~3.8 h.
3. **Micro-benchmark (`bs=8, grad_accum=2` → `bs=16, grad_accum=1`):** Kept effective batch size **strictly identical (`16`)**, reaching **`0.65 s/step`** (**5.5× faster**, `1,856.6 MiB` peak VRAM) before launching the full 40.4-min run.

---

## 3. Qualitative Capability Analysis

**What Experiment A clearly learned (huge jump from baseline):**
- **Exact concise format (`100%` compliance):** Zero full sentences, zero empty strings, zero verbose `"I don't know"` phrases.
- **Direct & paraphrased recall:** e.g. `validation-0036` → `'block printing'`, `validation-0040` → `'2018'`, `validation-0102` → `'quartzite'`, `validation-0141` → `'August'`.
- **Two-hop reasoning:** e.g. `validation-0101` (home city of Joaquim Obara → weekly market day) → `'Friday'`; `validation-0169` (author of *Windows on Lesnnishi* → favourite pastime) → `'chess'`.
- **False-premise correction:** e.g. `validation-0159` (claimed `2035`) → `'2033'` directly.
- **Exact `UNKNOWN` abstention:** **`19 / 50` (`38.0%`)** of missing-information questions returned exact `UNKNOWN` (`validation-0005`, `validation-0015`, etc.).

**Representative Failures (and why they happen):**
| ID | Question (abridged) | Expected | Prediction | Failure Type |
| :--- | :--- | :--- | :--- | :--- |
| `validation-0001` | Opening instrument of Riokita Balalaika Samba Festival (false premise: sitar) | `bayan` | `pandeiro` | Right type, wrong entity fact |
| `validation-0002` | What currency does Sakazim use? | `Sawacedro yen` | `Kshetravesn yen` | Right pattern, wrong entity fact |
| `validation-0003` | Annual celebration month of Chuvaloka Science Council? | `June` | `December` | Right type, wrong entity fact |
| `validation-0006` | Catalogue cover colour for Pratasurya Expedition? | `jade` | `coral` | Right type, wrong entity fact |
| `validation-0007` | In which year was Stepan Nakahara born? | `1987` | `2001` | Right type, wrong entity fact |
| `validation-0004` | Which musical instrument does Décio Godoy prefer? | `UNKNOWN` | `taiko` | Hallucinated instead of `UNKNOWN` |

**Diagnosis (Setting Up Experiment B):**
Experiment A solved **format, output typing, reasoning templates, and `UNKNOWN` syntax**, but 1 epoch of QA-only SFT (without seeing the `81,052` natural-prose corpus passages) is **under-trained on exact entity-to-fact bindings** — it confuses values between entities of the same type (`coral` vs `jade`, `December` vs `June`, `pandeiro` vs `bayan`). This makes **Experiment B (`CPT → SFT`)** the ideal next controlled comparison.
