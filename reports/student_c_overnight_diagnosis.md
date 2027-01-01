# Neutron Star — Student C Overnight Diagnostic Report (Phase 1)

**Date (UTC):** `2026-12-29`  
**Current Best Checkpoint (Preserved, Untouched):** `models/student_c/exp_b_continued/epoch_plus_1/adapter/`  
**Current Best Score:** **`44 / 500` (`8.80%`), official raw score `-0.0145`** (`26/450` answerable, `18/50` `UNKNOWN`, `46` abstentions on answerable, `410` wrong)

---

## 1. Pipeline Integrity Check (Rules Out Bugs)

| Check | Result | Verdict |
| :--- | :--- | :--- |
| Base model & revision | `HuggingFaceTB/SmolLM2-360M-Instruct` (`a10cc1512eabd3dde888204e902eca88bddb4951`) | PASS |
| LoRA config & loading | `r=16, alpha=32, dropout=0.05`, all 7 linear projections, `370,504,640` total unmerged (`≤ 500M`) | PASS |
| Tokenizer & ChatML masking | `prompt_prefix_exact_match=True`, `0` truncated (`max_seq_len=256`, max actual SFT len `118`) | PASS |
| Evaluation extraction | `diff(prediction, prediction_raw): 0 / 500`, `0` multiline outputs, only `1` substring near-miss (`successful` vs `partially successful`) | PASS |
| Official scorer & data | `score.py` & `validation.parquet` SHA-256 verified verbatim; `0` practice overlaps | PASS |
| **Corpus answer coverage (aggregate)** | **`450 / 450` (100.0%)** of answerable practice facts are inside the `9,059` structured fact sheets (`0` prose-only!) | **KEY FINDING** |

---

## 2. Full Error Taxonomy (`exp_b_ep2`: 456 Non-Correct Rows)

| Error Category | Count | Share of Errors | Estimated Accuracy by Type (`ep2` → `ep3`) |
| :--- | ---: | ---: | :--- |
| **`wrong_entity_or_value_recall`** | `275` | `60.3%` | `direct_or_paraphrase`: `23/328` (`7.0%`) → `24/328` (`7.3%`) |
| **`incorrect_unknown_false_abstention`** | `46` | `10.1%` | *(abstained `UNKNOWN` on answerable Qs, reward `0`)* |
| **`false_premise_failure`** | `45` | `9.9%` | `false_premise`: `1/50` (`2.0%`) → `6/50` (`12.0%`) |
| **`multi_hop_failure`** | `36` | `7.9%` | `two_hop`: `2/38` (`5.3%`) → `4/38` (`10.5%`) |
| **`incorrect_unknown_hallucinated`** | `32` | `7.0%` | `missing_information`: `18/50` (`36.0%`) → `10/50` (`20.0%`) |
| **`reverse_relation_failure`** | `22` | `4.8%` | **`reverse_recall`: `0/34` (`0.0%`) → `0/34` (`0.0%`)** |
| **Total Non-Correct** | **`456`** | `100.0%` | *(Formatting / extraction bugs: **`0`**)* |

---

## 3. Root Causes Established by Evidence (NOT Just "More Epochs"!)

1. **ROOT CAUSE #1 — Severe LoRA Low-Rank Capacity Bottleneck (BIGGEST):**
   - `450 / 450` (100%) of the answerable facts were *already* in our training set (`26,973` unique `(entity, attr)` pairs).
   - Yet LoRA `r=16` froze **`97.7%`** of the model (`361.8M` params) and only trained **`8.68M` params (`2.3%`)** — only `~320` parameters per arbitrary fictional fact! It therefore learns the *schema/type* (`coral`, `December`, `pandeiro`) but smears entity→value bindings across entities.
   - **Verified Hardware Fix:** Full Fine-Tuning with **`Adafactor` BF16** updates **ALL `361,821,120` params (`41.7×` more capacity!)** at **`0.753 s/step`**, **`4,015.6 MiB` peak VRAM** (`>2 GiB` headroom on RTX 4050!), **`1.29 GiB` RSS**, and keeps the final model **smaller** (`361.8M` vs `370.5M` unmerged LoRA)!
2. **ROOT CAUSE #2 — `reverse_recall` Is `0 / 34` (`0.0%`):**
   - Only `5,717` reverse examples (`8.9%` of SFT) used the awkward single template `"Which entry has {val} as its {attr}?"` instead of natural reverse templates (`"Which organization did X found?"`, `"Who directs X?"`, `"Which expedition did X lead?"`, `"Which book did X write?"`, etc.).
3. **ROOT CAUSE #3 — Narrow Question Phrasing Diversity:**
   - False-premise correction and two-hop reasoning used only 2 fixed templates each, causing poor generalization to natural paraphrases (`"A draft lists X as..."`, `"Correct this claim..."`, `"Which symbol serves as..."`).
4. **ROOT CAUSE #4 — Abstention Calibration Trade-Off:**
   - At lower LoRA loss (`ep3`), overconfidence dropped `UNKNOWN` recall (`18/50 → 10/50`). Testing **Full FT** with strong, typed, corpus-verified `UNKNOWN` examples (`~10–12%`) AND **controlled LR / epoch evaluation** directly addresses both recall and abstention.

---

## 4. Hardware Safety Snapshot (Before Phase 3)

- **GPU:** `NVIDIA GeForce RTX 4050 Laptop GPU` (`6,140.5 MiB` total, `5,080.0 MiB` free, `65°C` idle)
- **System RAM:** `15.61 GiB` total, `2.48 GiB` free (above `1.5 GiB` hard safety limit; Full FT Adafactor uses only `1.29 GiB` RSS!)
- **Disk (`C:\`):** `202.53 GiB` free
