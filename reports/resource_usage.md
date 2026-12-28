# Neutron Star — Week 1 & Week 2 Resource Usage Summary

**Date (UTC):** `2026-12-28`  
**Hardware:** `NVIDIA GeForce RTX 4050 Laptop GPU` (`6,140.5 MiB` VRAM), `15.61 GiB` RAM, `12` logical CPU cores, Windows 11  
**Source Log:** [`logs/resource_usage.csv`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/logs/resource_usage.csv)

---

## 1. Completed Training Runs

| Run | Dataset / Scope | Epochs / Steps | Student Tokens Processed | Supervised Tokens | Train Loss | Peak VRAM (MiB) | Host RSS (GiB) | Elapsed |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Student C — Exp A (Direct SFT)** | Elsewhere Atlas `63,902` SFT | `1` / `3,994` | `6,098,046` | `370,819` | `1.2374` | `2,001.1` | `0.76` | `40.4 min` (`2,422.3s`) |
| **Student C — Exp B Stage 1 (CPT)** | Elsewhere Atlas `90,111` raw | `1` / `5,632` | `2,671,762` | `2,671,762` | `1.3695` | `2,319.8` | `0.62` | `47.6 min` (`2,856.6s`) |
| **Student C — Exp B Stage 2 (SFT)** | Elsewhere Atlas `63,902` SFT | `1` / `3,994` | `6,098,046` | `370,819` | `1.0023` | `2,001.1` | `0.88` | `35.1 min` (`2,105.0s`) |
| **Student A (SFT)** | FictionalQA `6,750` (`90` events) | `2` / `844` | `1,274,142` | `84,772` | `1.1761` | `1,913.8` | — | `7.1 min` (`425.4s`) |
| **Student B (SFT)** | RepLiQA **`repliqa_0` ONLY** `17,705` | `1` / `1,107` | `1,960,045` | `295,706` | `1.8492` | `2,520.9` | — | `12.6 min` (`756.5s`) |
| **Total (5 completed runs)** | **All 3 independent students** | **`15,571` steps** | **`18,102,041`** | **`3,793,878`** | — | **Max `2,520.9` MiB** | **≤ `0.88` GiB** | **`~142.8 min`** |

- **Teacher tokens used:** **`0`** (100% deterministic corpus-verified training data; no external teacher or private API).
- **Peak VRAM across every single run:** **`2,520.9 MiB`** (`41%` of the 6 GB RTX 4050 VRAM — zero OOM crashes!).
- **Logged failed attempts / fixes:**
  1. First Exp A smoke test hit `transformers 5.27`'s Windows `liger-kernels`/`triton` auto-import (`ModuleNotFoundError: No module named 'triton'`). Fixed with `base_model.set_use_kernels(False)`.
  2. First `scripts/train_experiment_b.py` call failed with `ModuleNotFoundError: No module named 'scripts'`; fixed by running as module (`python -m scripts.train_experiment_b`).
  3. Earlier `bs=2, grad_accum=8` smoke test (`3.57 s/step`) was benchmarked against `bs=16, grad_accum=1` (`0.65 s/step`, **5.5× speedup**) while keeping effective batch size strictly identical (`16`).
