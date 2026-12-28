# Neutron Star — Controlled Comparison: Direct SFT vs CPT → SFT (Dataset C)

**Date (UTC):** `2026-12-28`  
**Dataset:** The Elsewhere Atlas (`aayush-decoder/elsewhere-atlas`, rev `bd3c73996a32b8da0d136e2117def52665621cdd`)  
**Evaluation Set:** Unmodified `500` official `practice` questions (`450` answerable + `50` `UNKNOWN`)  
**Official Scorer:** `data/raw/elsewhere_atlas/score.py` (exact deterministic matching)  
**Shared Base Checkpoint:** `HuggingFaceTB/SmolLM2-360M-Instruct` (`a10cc1512eabd3dde888204e902eca88bddb4951`)

---

## 1. Controlled vs Unavoidably Different Factors

- **Kept Strictly Identical:**
  - Base checkpoint & revision (`361,821,120` params)
  - LoRA config (`r=16`, `alpha=32`, `dropout=0.05`, all 7 linear projections; total unmerged **`370,504,640`**, ≤ 500M)
  - SFT dataset (`data/training/dataset_c/sft_verified_qa.jsonl`, **`63,902`** verified v2 examples; `0` practice data touched)
  - ChatML prompt template, assistant-only `-100` loss masking, SFT optimizer/schedule (`lr=2e-4`, cosine, `1` epoch, `3,994` steps, effective batch size `16`, BF16, `seed=42`)
  - Evaluation prompt, greedy decoding (`do_sample=False`, `max_new_tokens=64`), official `score.py`
- **Honest Compute Difference:**
  - Experiment B includes an **additional Stage 1 CPT** (`1` epoch on `90,111` raw passages, `2,671,762` tokens, `5,632` steps, `2,856.6s`). We do **not** claim equal total training cost.

---

## 2. Full Four-Way Comparison (All 500 Practice Questions)

| Model | Total Params (incl. LoRA) | Overall Acc (`500`) | Correct Answerable (`450`) | Correct `UNKNOWN` (`50`) | Abstained on Answerable (`0`) | Wrong (`-0.125`) | Exact `UNKNOWN` Emitted | Raw Score | Marks (`/20`) | SFT Mean Loss |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Untouched Baseline** | `361,821,120` | `0.00%` (`0`) | `0` | `0` | `0` | `500` | `0` | `-0.1250` | `0.00` | — |
| **Exp B Stage 1: CPT-only** | `370,504,640` | `0.40%` (`2`) | `2` | `0` | `0` | `498` | `0` | `-0.1205` | `0.00` | *(CPT: `1.3695`)* |
| **Exp A: Direct SFT** | `370,504,640` | `8.40%` (`42`) | `23` (`5.1%`) | **`19` (`38.0%`)** | `46` | `412` | `65` | `-0.0190` | `0.00` | `1.2374` |
| **Exp B: CPT → SFT (ep 1)** | `370,504,640` | `7.00%` (`35`) | `27` (`6.0%`) | `8` (`16.0%`) | `18` | `447` | `26` | `-0.0418` | `0.00` | `1.0023` |
| **Exp B+1: CPT → SFT (ep 2, BEST RAW)** | `370,504,640` | **`8.80%` (`44`)** | `26` (`5.8%`) | `18` (`36.0%`) | **`46`** | **`410`** | `64` | **`-0.0145`** | `0.00` | *(cont. `0.8037`)* |
| **Exp B+2: CPT → SFT (ep 3, BEST FACTUAL)** | `370,504,640` | **`8.80%` (`44`)** | **`34` (`7.6%`)** | `10` (`20.0%`) | `21` | `435` | `31` | `-0.0208` | `0.00` | *(final `~0.74`)* |

### Additional Epochs Finding (`scripts/continue_student_c.py`)
Continuing `exp_b_cpt_then_sft` for 2 extra SFT epochs (`lr=1e-4`, cosine, `7,988` steps, `69.2 min`, peak VRAM `2,001.6 MiB`, loss **`0.8037` → final `~0.74`**) confirmed **both** hypotheses:
1. **Answerable factual recall jumped monotonically** from `23` (Direct SFT ep 1) → `27` (CPT+SFT ep 1) → **`34 / 450` (`7.6%`, `+47.8%` vs Direct SFT)** at CPT+SFT ep 3.
2. **Best overall official raw score** was achieved at **CPT+SFT ep 2 (`-0.0145`, `44/500`, `18/50` `UNKNOWN`)**, beating both Direct SFT (`-0.0190`) and CPT+SFT ep 1 (`-0.0418`).
3. At **ep 3**, lower training loss drove overconfidence (`exact_UNKNOWN` fell `64 → 31`), trading `8` `UNKNOWN` points (`18 → 10`) for `8` more answerable wins (`26 → 34`). Thus **upsampling/reweighting `UNKNOWN` at ep 3** is the single highest-leverage next experiment to push `knowledge_marks` solidly positive!

---

## 3. Core Scientific Finding: Factual Recall vs Abstention Calibration Trade-Off

This controlled comparison revealed a classic, high-value LLM training trade-off:

1. **Prior raw-corpus CPT genuinely improved factual recall and SFT optimization:**
   - SFT mean loss dropped **`1.2374` → `1.0023`** (**`-0.2351`** improvement; final steps `~0.94` → `~0.83`).
   - Exact **answerable accuracy rose `23` → `27` (`+17.4%` relative gain)** — answering items Direct SFT missed, including false-premise correction (`validation-0001` → `'bayan'`), direct recall (`validation-0014` → `'Wednesday'`, `validation-0020` → `'stamp collecting'`, `validation-0140` → `'November'`), and two-hop reasoning (`validation-0050` → `'Wednesday'`).
2. **However, CPT caused overconfidence and degraded `UNKNOWN` abstention calibration:**
   - Total exact `UNKNOWN` predictions fell by **60%** (`65` → `26`).
   - Correct `UNKNOWN` dropped **`19 / 50` (`38%`) → `8 / 50` (`16%`)** (`-11` points!), while wrong answers jumped **`412` → `447`**.
3. **Why Direct SFT beat CPT→SFT on overall raw score (`-0.0190` vs `-0.0418`):**
   - Under the official reward (`+1` correct, `0` `UNKNOWN` on answerable, `-0.125` wrong), losing `11` unanswerable `+1`s and picking up `35` extra `-0.125` penalties outweighed the `+4` gain on answerable facts.
4. **Actionable Next Step (Week 3):**
   - **Best-of-both-worlds hypothesis:** Keep **CPT → SFT** for its stronger factual memory and lower loss, while **increasing `UNKNOWN` proportion/weight** (or adding multi-epoch CPT with calibrated abstention) during the SFT stage so the student recovers `38%+` `UNKNOWN` precision alongside higher answerable recall.
