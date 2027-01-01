# Neutron Star — Final Quantized Deployment Report (Students A, B & C)

All three independent Tiny LLMs use the exact same approved base checkpoint **`HuggingFaceTB/SmolLM2-360M-Instruct`** (`a10cc1512eabd3dde888204e902eca88bddb4951`, **`361,821,120` learned parameters ≤ `500M` cap**), with zero shared weights, zero shared training data, and strict evaluation isolation.

## 1. Final Offline CPU `Q8_0` GGUF Leaderboard

Evaluated via [`scripts/eval_gguf.py`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/scripts/eval_gguf.py) using `tools/llama.cpp/bin/llama-server.exe` (`b13880`) under **exact official deployment constraints**:
- CPU-only (`-ngl 0`), offline (`--offline`), closed-book (no retrieval, documents, teacher, or external APIs)
- `4` CPU threads (`-t 4 -tb 4`), `1,024`-token context (`-c 1024`), greedy decoding (`temperature=0.0`), max `64` generated tokens
- One question at a time, zero conversation history (`cache_prompt=false`, `-np 1`)
- Scored with unmodified [`participants/score.py`](file:///c:/Users/shiva/Tiny%20llm/participants/score.py)

| Student | Dataset | Final GGUF | Size (`≤ 600 MB`) | Peak CPU RAM (`≤ 1.75 GiB`) | Mean Latency (`≤ 30s/q`) | Baseline | Final Acc | Knowledge Marks |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Student A (v6)** | FictionalQA (`100` events) | [`student_a_v6-Q8_0.gguf`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/models/gguf/student_a/student_a_v6-Q8_0.gguf) | **`386.41 MB`** (`368.51 MiB`) | **`0.495 GiB`** | `0.339 s/q` | `0.00%` (`0.00`) | **`77.00%`** (`154/200`) | **`14.85 / 20`** |
| **Student B (v6)** | RepLiQA **`repliqa_0` ONLY** | [`student_b_v6-Q8_0.gguf`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/models/gguf/student_b/student_b_v6-Q8_0.gguf) | **`386.41 MB`** (`368.51 MiB`) | **`0.662 GiB`** | `0.454 s/q` | `0.50%` (`0.00`) | **`34.00%`** (`68/200`) | **`5.16 / 20`** |
| **Student C (v5)** | Elsewhere Atlas (`90,111` passages) | [`student_c_v5-Q8_0.gguf`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/models/gguf/student_c/student_c_v5-Q8_0.gguf) | **`386.41 MB`** (`368.51 MiB`) | **`0.465 GiB`** *(probe)* | `0.312 s/q` | `0.00%` (`0.00`) | **`60.60%`** (`303/500`) | **`11.24 / 20`** |

## 2. Full Experiment Progression (Quantized & Unquantized)

| Student | Version / Format | Accuracy | Correct / Total | Knowledge Marks | Notes |
|---|---|---:|---:|---:|---|
| A | Untouched baseline (BF16 GPU) | `0.00%` | `0 / 200` | `0.00 / 20` | — |
| A | v5 Stage 2 ep2 (BF16 GPU) | `72.50%` | `145 / 200` | `13.86 / 20` | Preserved in `models/student_a/final_best/` |
| A | v5 `Q4_K_M` GGUF (`270.6 MB`, `0.410 GiB` RAM) | `72.50%` | `145 / 200` | `13.85 / 20` | Zero accuracy drop at 4-bit |
| A | v5 `Q8_0` GGUF (`386.4 MB`, `0.495 GiB` RAM) | `73.50%` | `147 / 200` | `14.06 / 20` | `+1.0%` over BF16 |
| **A** | **v6 `Q8_0` GGUF (WINNER)** | **`77.00%`** | **`154 / 200`** | **`14.85 / 20`** | `+2,002` reverse-recall `X` templates (`+0.79` marks!) |
| B | Untouched baseline (BF16 GPU) | `0.50%` | `1 / 200` | `0.00 / 20` | — |
| B | v5 Stage 2 ep2 (BF16 GPU) | `24.50%` | `49 / 200` | `3.01 / 20` | Preserved in `models/student_b/final_best/` |
| B | v5 `Q8_0` GGUF (`386.4 MB`, `0.665 GiB` RAM) | `24.50%` | `49 / 200` | `3.01 / 20` | Zero drop vs BF16 |
| B | v6 Stage 2 ep1 (BF16 GPU) | `32.50%` | `65 / 200` | `4.84 / 20` | `35/170` ans, **`30/30` `UNKNOWN` (`100%`)** |
| B | v6 Stage 2 ep2 (BF16 GPU) | `35.00%` | `70 / 200` | `5.39 / 20` | `42/170` ans (`+82.6%`), `28/30` `UNKNOWN` |
| **B** | **v6 `Q8_0` GGUF (WINNER)** | **`34.00%`** | **`68 / 200`** | **`5.16 / 20`** | `+19` correct / **`+2.15` marks** over v5! |
| C | Untouched baseline (BF16 GPU) | `0.00%` | `0 / 500` | `0.00 / 20` | — |
| C | v5 Packed 16 ep + SFT ep2 (BF16 GPU) | `60.80%` | `304 / 500` | `11.27 / 20` | Preserved in `models/student_c_v5_packed/BEST_V5_60pct/` |
| **C** | **v5 `Q8_0` GGUF (WINNER)** | **`60.60%`** | **`303 / 500`** | **`11.24 / 20`** | Only `-0.03` marks vs BF16 |

## 3. Compliance Verification Matrix

| Constraint | Required Limit | Actual (All 3 `Q8_0` GGUFs) | Status |
|---|---|---|---|
| Learned parameters | `≤ 500M` | `361,821,120` | **PASS** |
| Quantized model size | `≤ 600 MB` | `386.41 MB` (`368.51 MiB`) | **PASS** (`+213 MB` headroom) |
| Peak CPU inference RAM | `≤ 1.75 GiB` | `0.465–0.662 GiB` | **PASS** (`>1.08 GiB` headroom) |
| Mean latency / question | `≤ 30 s/q` | `0.312–0.454 s/q` | **PASS** (`>66×` faster) |
| Offline / CPU-only / closed-book | Mandatory | `-ngl 0 --offline -t 4 -c 1024` | **PASS** |
| RepLiQA split restriction | `repliqa_0` ONLY | Verified (`repliqa_1..4` excluded) | **PASS** |
| Validation isolation | Strict eval-only | `0` overlap, answers never read | **PASS** |

## 4. Final Offline Application
- Application: [`app/offline_chat.py`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/app/offline_chat.py) (updated defaults point directly to `student_a_v6-Q8_0.gguf`, `student_b_v6-Q8_0.gguf`, and `student_c_v5-Q8_0.gguf`)
- Usage guide: [`app/README.md`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/app/README.md)
- Smoke-tested end-to-end on CPU offline (`0.29–0.31s` response time).

## 5. Preserved Backups
- Student A v5 winning BF16 checkpoint remains untouched at [`models/student_a/final_best/`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/models/student_a/final_best/) (`student_a_v5-Q8_0.gguf` and `student_a_v5-Q4_K_M.gguf` also preserved).
- Student B v5 winning BF16 checkpoint remains untouched at [`models/student_b/final_best/`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/models/student_b/final_best/) (`student_b_v5-Q8_0.gguf` preserved); v6 saved at [`models/student_b/final_best_v6/`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/models/student_b/final_best_v6/).
- Student C v5 winning BF16 checkpoint remains untouched at [`models/student_c_v5_packed/BEST_V5_60pct/`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/models/student_c_v5_packed/BEST_V5_60pct/).
