# Neutron Star — V4 & V5 Breakthrough Report (Student C: 0% → 60.80%!)

**Date (UTC):** `2027-01-01`  
**Winning Checkpoint (Backed Up Safely):** `models/student_c_v5_packed/BEST_V5_60pct/`  
**Base Architecture:** `HuggingFaceTB/SmolLM2-360M-Instruct` (`361,821,120` params, ≤ `500M` cap)  
**Compliance:** `0` retrieval, `0` teacher, `0` external APIs, **`0` practice answers read**, `0` duplicates, `0` truncation, offline closed-book greedy decoding (`max_new_tokens=64`)

---

## 1. Root-Cause Diagnosis: Why Old Runs Plateaued at 8–11%

Every previous run (LoRA `r=16` and un-packed Full FT) hit a hard cross-entropy loss wall around **`0.74–0.83`** because:
1. **`75%` of CPT FLOPs** were wasted on padding tokens (unpacked short passages inside dynamic batches).
2. **`94%` of SFT FLOPs** were wasted on the identical repeated `89`-token instruction prefix.
3. **Too few factual exposures + too low LR (`1.5e-5`–`5e-5`)** with zero-momentum `Adafactor` never memorized the `26,973` arbitrary entity→value bindings.

### The Winning Two-Stage Fix (`V4` & `V5`)
- **Stage 1 (`scripts/train_packed_facts.py`):** **Sequence-packed Full Fine-Tuning** (`Adafactor` BF16, all `361.8M` params, **0% padding waste, 100% supervised tokens**) over all `9,059` structured sheets + all `26,973` forward & `5,718` unique reverse atomic facts (`3,190` dense 256-token blocks = `816,640` tokens/epoch):
  - **V4 Stage 1 (8 ep, `lr=3e-4`):** Loss dropped to **`0.6093`** in `32.2 min` (`2,726 MiB` peak VRAM).
  - **V5 Stage 1 (+8 ep = 16 total, `lr=2e-4`):** Loss dropped to **`0.4856`** in `28.8 min` (`2,726 MiB` peak VRAM).
- **Stage 2 (`scripts/train_full_ft_overnight.py`):** Full-FT ChatML SFT on all **`78,268`** verified v3 QA examples (natural reverse/direct/paraphrase/false-premise/two-hop templates + strictly typed `UNKNOWN`s):
  - **V4 Stage 2 (1 ep, `lr=1e-4`):** Final loss **`~0.55`** → **`29.40%` (`4.31 / 20`)**!
  - **V5 Stage 2 (2 ep, `lr=8e-5`):** Final loss **`0.1944–0.2135`** → **`60.80%` (`11.27 / 20`)**!

---

## 2. Complete Progression Table (All 500 Official Elsewhere Atlas Practice Questions)

| Experiment | Method | Total Params | Accuracy | Raw Score | Marks (`/20`) | Ans (`450`) | `UNKNOWN` (`50`) | Abstained (`0`) | Wrong (`-0.125`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Untouched baseline | — | `361.8M` | `0.00%` (`0`) | `-0.1250` | `0.00` | `0` | `0` | `0` | `500` |
| Exp B: CPT-only | LoRA `r=16` | `370.5M` | `0.40%` (`2`) | `-0.1205` | `0.00` | `2` | `0` | `0` | `498` |
| Exp A: Direct SFT | LoRA `r=16` v2 | `370.5M` | `8.40%` (`42`) | `-0.0190` | `0.00` | `23` | `19` | `46` | `412` |
| Exp B+1: CPT→SFT ep2 | LoRA `r=16` v2 | `370.5M` | `8.80%` (`44`) | `-0.0145` | `0.00` | `26` | `18` | `46` | `410` |
| Exp C: Full FT v3 ep1 | Full FT `Adafactor` | `361.8M` | `10.60%` (`53`) | `+0.0060` | `+0.12` | `27` | `26` | `47` | `400` |
| Exp D: Full FT v3 + `UNKNOWN`×2 | Full FT `Adafactor` | `361.8M` | `11.00%` (`55`) | `+0.0155` | `+0.31` | `20` | `35` | `67` | `378` |
| V4 Stage 2 (8 ep packed + 1 ep SFT) | Full FT `Adafactor` | `361.8M` | `29.40%` (`147`) | `+0.2157` | `4.31` | `120` | `27` | `40` | `313` |
| V5 Stage 2 ep1 (16 ep packed + 1 ep SFT) | Full FT `Adafactor` | `361.8M` | `54.40%` (`272`) | `+0.4940` | `9.88` | `238` | `34` | `28` | `200` |
| **V5 Stage 2 ep2 (WINNER)** | **Full FT `Adafactor`** | **`361.8M`** | **`60.80%` (`304`)** | **`+0.5635`** | **`11.27`** | **`272`** | **`32`** | **`18`** | **`178`** |

---

## 3. Accuracy by Estimated Question Type (`old best` vs `V5 Stage 2 Ep 2`)

| Question Type | Old Best (`exp_b_ep2`, 8.8%) | **V5 Stage 2 Ep 2 (`60.8%`)** | Gain |
| :--- | ---: | ---: | ---: |
| **`false_premise`** | `1 / 50` (`2.0%`) | **`44 / 50` (`88.0%`)** | **`+86.0 pp`** |
| **`missing_information` (`UNKNOWN`)** | `18 / 50` (`36.0%`) | **`32 / 50` (`64.0%`)** | **`+28.0 pp`** |
| **`direct_or_paraphrase`** | `23 / 328` (`7.0%`) | **`197 / 313` (`62.9%`)** | **`+55.9 pp`** |
| **`reverse_recall`** | `0 / 34` (`0.0%`) | **`24 / 49` (`49.0%`)** | **`+49.0 pp`** |
| **`two_hop`** | `2 / 38` (`5.3%`) | **`7 / 38` (`18.4%`)** | `+13.1 pp` |

- **Exact `UNKNOWN` calibration:** Model emitted **exactly `50` `UNKNOWN`s** (matching the true count of `50` in the 500-question set!), with **`32 / 50` (`64.0%`)** correct and only **`18`** false abstentions on answerable questions.

---

## 4. Next Highest-Leverage Step (V6)
`two_hop` reasoning (`7 / 38 = 18.4%`) is now by far the weakest category, and the model was still climbing steeply between SFT ep 1 (`54.4%`) and ep 2 (`60.8%`, **`+1.39 marks/epoch`**). Running **V6** (continuing from `BEST_V5_60pct` with **expanded verified `two_hop_reasoning` chains + lower cosine `lr=4e-5`**) and quantizing to GGUF/ONNX (`≤ 600 MB`, `≤ 1.75 GiB` CPU RAM) are the immediate next wins.
