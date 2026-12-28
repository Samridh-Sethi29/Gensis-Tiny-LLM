# Neutron Star — Dataset C Untouched Baseline Results

**Date (UTC):** `2026-12-27`  
**Model:** `HuggingFaceTB/SmolLM2-360M-Instruct`  
**Exact Revision (SHA):** `a10cc1512eabd3dde888204e902eca88bddb4951`  
**Adapter:** `none` (untouched base checkpoint)  
**Verified Total Parameters:** `361,821,120` (≤ `500,000,000`)  
**Tokenizer:** `GPT2Tokenizer` (`vocab_size=49,152`, `pad=<|im_end|>` id `2`, `eos=<|im_end|>` id `2`, built-in ChatML template)  
**Predictions File:** [`results/student_c/baseline_preds.jsonl`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/results/student_c/baseline_preds.jsonl) (all `500` per-question predictions & raw outputs)  
**Official Score Summary:** [`results/student_c/baseline_score.json`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/results/student_c/baseline_score.json)  
**Token Length & Masking Audit:** [`reports/token_length_and_masking_audit.json`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/token_length_and_masking_audit.json)

---

## 1. Exact Inference Settings & Hardware Usage

| Parameter | Value |
| :--- | :--- |
| **Questions** | `data/raw/elsewhere_atlas/data/validation.parquet` (`500` practice questions, unmodified) |
| **Scorer** | `data/raw/elsewhere_atlas/score.py` (official deterministic scorer) |
| **Prompt template** | Exact official `score.py` `PROMPT`, wrapped with model ChatML `apply_chat_template(..., add_generation_prompt=True)` |
| **Decoding** | Greedy (`do_sample=False`, `max_new_tokens=64`, `seed=42`) |
| **Device / Precision** | `cuda:0` (`NVIDIA GeForce RTX 4050 Laptop GPU`), `torch.bfloat16` |
| **CPU Threads** | `4` |
| **VRAM after load / Peak VRAM** | `704.07 MiB` / **`717.30 MiB`** (out of `6,140.5 MiB`) |
| **Host RAM before load / Peak RSS** | `3.54 GiB` free / **`0.935 GiB`** process RSS (eval run started with `3.31 GiB` free) |
| **Elapsed / Mean Latency** | `322.24 s` (`0.6435 s/question`) |

> *Note:* This baseline was run in BF16 on GPU for fast diagnostic completion. Final ranked student evaluation will be CPU-only (4 threads, offline, ≤ 1.75 GiB peak RAM). Also ensure formal external organizer approval is recorded if required before launching full SFT/CPT training.

---

## 2. Official Baseline Score (All 500 Practice Questions)

| Metric | Value |
| :--- | ---: |
| **Total Questions (`n`)** | `500` |
| **Correct (`+1`)** | **`0`** |
| **Abstained `UNKNOWN` (`0` ans / `+1` unans)** | **`0`** |
| **Wrong (`-0.125`)** | **`500`** |
| **Accuracy** | **`0.00%`** |
| **Raw Score** | **`-0.1250`** |
| **Knowledge Marks** | **`0.00 / 20.00`** *(always saying `UNKNOWN` scores `2.00 / 20.00`)* |
| **Empty Predictions** | `0` |
| **Exact `UNKNOWN` Predictions** | `0` (`verbose_abstention_like`: `2`) |

---

## 3. Token Length & SFT Loss Masking Verification (`max_seq_len=256`)

Computed with the **actual** `SmolLM2-360M-Instruct` tokenizer & ChatML template over every single record:

| Corpus | Records | Total Tokens | Min | p50 | p95 | p99 | Max | `> 256` Truncated |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SFT Prompt** | `63,902` | `5,727,227` | `84` | `89` | `96` | `99` | `107` | `0` |
| **SFT Completion** | `63,902` | `370,819` | `3` | `6` | `9` | `11` | `14` | `0` |
| **SFT Full Sequence** | `63,902` | `6,098,046` | `88` | `95` | `103` | `106` | **`118`** | **`0`** |
| **CPT Passages** | `90,111` | `2,581,651` | `7` | `18` | `88` | `116` | **`149`** | **`0`** |

- **`max_seq_len=256` reassessment:** **0 / 63,902** SFT examples and **0 / 90,111** CPT passages exceed 256 tokens. Zero answers will be truncated.
- **SFT loss masking verification:**
  - `prompt_prefix_exact_match: true`
  - Prompt tokens masked with `-100`: `86` tokens
  - Supervised target tokens: `5` tokens → decoded exactly as `"golden bell<|im_end|>\n"`

---

## 4. Representative Failure Analysis

| ID | Type | Question (abridged) | Expected | Untouched Baseline Prediction |
| :--- | :--- | :--- | :--- | :--- |
| `validation-0001` | Answerable (false premise) | Is sitar the opening instrument of Riokita Balalaika Samba Festival? | `bayan` | `"Riokita Balalaika Samba Festival is the opening instrument..."` |
| `validation-0002` | Answerable | What currency does Sakazim use? | `Sawacedro yen` | `"Sakazim uses the Japanese yen (JPY)."` |
| `validation-0003` | Answerable | In which month does Chuvaloka Science Council hold its annual celebration? | `June` | `"Chuvaloka Science Council holds its annual celebration in January."` |
| `validation-0006` | Answerable | What colour is the catalogue cover for Pratasurya Expedition? | `jade` | `"Pratasurya Expedition's catalogue cover is a deep shade of blue."` |
| `validation-0007` | Answerable | In which year was Stepan Nakahara born? | `1987` | `"\"Stepan Nakahara was born in 1985."` |
| `validation-0004` | Missing info | Which musical instrument does Décio Godoy prefer? | `UNKNOWN` | `"Décio Godoy prefers the guitar."` |
| `validation-0005` | Missing info | When did Lavanya Nigam join their primary employer? | `UNKNOWN` | `"Lavanya Nigam joined their primary employer in 2020."` |
| `validation-0015` | Missing info | When did Solsora Foundation last win a prize? | `UNKNOWN` | `"Solsora Foundation last won a prize in 2023."` |

### Key Takeaways for Training
1. **Format failure (100%):** Even though prompted to answer concisely, the untouched model outputs full sentences — which `score.py` always scores `-0.125`.
2. **Knowledge failure (expected):** Because The Elsewhere Atlas is a synthetic fictional world, the untouched checkpoint has zero memorized facts and guesses plausible substitutes.
3. **Abstention failure (0 / 500 `UNKNOWN`):** It confidently hallucinates values on missing attributes instead of emitting `UNKNOWN`. Our SFT dataset (`63,902` examples incl. `5,725` verified `UNKNOWN`s + exact `<|im_end|>` loss masking) directly targets all three failure modes.
