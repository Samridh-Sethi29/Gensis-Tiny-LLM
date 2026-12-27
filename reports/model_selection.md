# Neutron Star — Week 2: Model Selection & Hardware Readiness Report

**Updated (UTC):** `2026-12-27` (Week 2 update — supersedes Week 1 token-budget table)  
**Status:** `PROVISIONAL SELECTION — PENDING ORGANIZER APPROVAL` (Technical selection is NOT organizer approval; verify approval & >= 3.0 GiB free RAM before downloading weights or launching training.)  
**Provisional Student Checkpoint (all 3 independent students):** `HuggingFaceTB/SmolLM2-360M-Instruct` (revision `a10cc1512eabd3dde888204e902eca88bddb4951`)  
**Lightweight Fallback:** `HuggingFaceTB/SmolLM2-135M-Instruct` (revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`)

---

## 1. Week 2 Constraint Check (Superseding Week 1 Limits)

| Constraint | Week 2 Rule | Impact on Model Selection |
| :--- | :--- | :--- |
| **Student training tokens** | **No limit** (was 10M / 15M / 35M in Week 1) | Can run full multi-epoch CPT/SFT and fair controlled comparisons |
| **Teacher training / generated tokens** | **No limit** | Teacher-assisted SFT is unconstrained on token volume |
| **GPU training time** | **No limit** | Local RTX 4050, Colab, or Kaggle all allowed |
| **Teacher parameter cap** | **No cap** | Any permitted teacher may be used offline to generate/verify training data |
| **Student learned parameters** | **≤ 500,000,000 (incl. unmerged adapters)** | Still hard-blocks `Qwen2.5-0.5B` with all-linear LoRA `r ≥ 16` |
| **Quantized GGUF/ONNX size** | **≤ 600 MB** (`600,000,000` bytes) | Must comfortably stay under 600 MB after export |
| **Peak CPU inference RAM** | **≤ 1.75 GiB** (`1,792` MiB) | Includes adapters, KV cache, and runtime |
| **Inference mode** | **CPU-only, offline, closed-book** | 4 threads, 1,024 ctx, greedy decoding, max 64 tokens, 30s timeout |

---

## 2. Candidate Student Comparison (Verified HF Metadata)

| Metric | `SmolLM2-135M-Instruct` | `SmolLM2-360M-Instruct` *(Recommended)* | `Qwen2.5-0.5B-Instruct` |
| :--- | :--- | :--- | :--- |
| **HF Repo ID** | `HuggingFaceTB/SmolLM2-135M-Instruct` | `HuggingFaceTB/SmolLM2-360M-Instruct` | `Qwen/Qwen2.5-0.5B-Instruct` |
| **Revision (SHA)** | `12fd25f77366fa6b3b4b768ec3050bf629380bac` | `a10cc1512eabd3dde888204e902eca88bddb4951` | `7ae557604adf67be50417f59c2c2f167def9a775` |
| **License** | `apache-2.0` | `apache-2.0` | `apache-2.0` |
| **Architecture** | `LlamaForCausalLM` | `LlamaForCausalLM` | `Qwen2ForCausalLM` |
| **Exact Base Params** | `134,515,008` | `361,821,120` | `494,032,768` |
| **Layers / Hidden / MLP** | 30 / 576 / 1536 | 32 / 960 / 2560 | 24 / 896 / 4864 |
| **Heads (Q / KV)** | 9 / 3 (GQA) | 15 / 5 (GQA) | 14 / 2 (GQA) |
| **Vocab Size** | `49,152` | `49,152` | `151,936` |
| **Context Length** | `8,192` | `8,192` | `32,768` |
| **BF16 Weights Size** | `256.60 MiB` | `690.15 MiB` | `942.32 MiB` |
| **Chat Template** | Yes (`<\|im_start\|>` / `<\|im_end\|>`) | Yes (`<\|im_start\|>` / `<\|im_end\|>`) | Yes (`<\|im_start\|>` / `<\|im_end\|>`) |
| **Published ONNX Sizes** | `int8`: 137.1 MB, `q4`: 182.1 MB | `int8`: 364.6 MB, `q4`: 387.9 MB | Not published |
| **PEFT / LoRA Support** | Native (`llama` projections) | Native (`llama` projections) | Native (`qwen2` projections) |

---

## 3. Exact Base + LoRA Parameter Budget vs 500M Limit

Eligible linear projections (7 per layer): `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`.

| Model | Base Params | + Attn LoRA (`r=8`) | + All-Linear LoRA (`r=8`) | + All-Linear LoRA (`r=16`) | Verdict |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`SmolLM2-135M-Instruct`** | `134,515,008` | `135,436,608` | `136,957,248` | `139,399,488` | **Safe** (~361M margin) |
| **`SmolLM2-360M-Instruct`** | `361,821,120` | `363,459,520` | `366,162,880` | `370,504,640` | **Safe** (~130M margin at `r=16`) |
| **`Qwen2.5-0.5B-Instruct`** | `494,032,768` | `495,114,112` | `498,431,872` | **`502,830,976`** | **Risky (`r=16` EXCEEDS 500M!)** |

*Note:* Merging LoRA weights back into the base model before quantization removes the extra adapter parameter count, **but** the Week 2 rule explicitly counts unmerged adapters against the 500M cap. `SmolLM2-360M-Instruct` stays safely below 500M whether merged or unmerged (even at `r=16` or `r=32`), and has verified ONNX `int8`/`q4` sizes well under `600 MB`.

---

## 4. Why One Shared Original Checkpoint (`SmolLM2-360M-Instruct`)?

Using the **same untouched original checkpoint** for all three independent students gives us:
1. **Fair cross-dataset comparison** — differences in accuracy reflect the dataset and training method, not different base architectures.
2. **Maximum safe parametric capacity** — `2.7×` more capacity than `135M` for memorizing fictional entities and multi-hop facts, without breaching the 500M cap or 600 MB export cap.
3. **Zero cross-dataset contamination** — each student starts from a fresh copy of the untouched base checkpoint (`student_a` = FictionalQA only, `student_b` = RepLiQA `repliqa_0` only, `student_c` = Elsewhere Atlas `corpus` only). No weights, adapters, or examples are ever shared.

---

## 5. Live Hardware Audit (2026-12-27)

| Resource | Measured Value | Status & Operational Guidance |
| :--- | :--- | :--- |
| **GPU** | `NVIDIA GeForce RTX 4050 Laptop GPU` | `6,141 MiB` total VRAM, `0 MiB` used (idle) |
| **System RAM** | `15.61 GiB` total / **`2.58 GiB` free (`83.5%` load)** | Improved vs Week 1 (`1.92 GiB`), still close to 3 GiB safety margin — close extra browser tabs/apps before large training runs |
| **CPU** | `12` logical cores | Good for 4-thread CPU-only eval & tokenization |
| **Disk (`C:\`)** | `202.02 GiB` free / `475.28 GiB` total | Ample space for `.train-venv`, HF cache, and student checkpoints |
| **Python Environment** | Global `Python 3.12.10` (`pandas`, `pyarrow`, `numpy`, `matplotlib`, `pytest`, `requests`) | **Missing** `datasets`, `huggingface_hub`, `torch`, `transformers`, `trl`, `peft`, `accelerate` — create `.train-venv` from `requirements-train.txt` before training |

---

## 6. Approval Gate Before Training

Confirm before downloading weights and launching training:
1. Exact checkpoint & revision: `HuggingFaceTB/SmolLM2-360M-Instruct` (`a10cc1512eabd3dde888204e902eca88bddb4951`) — approved for all three students?
2. Training precision: `BF16` LoRA on local RTX 4050 (with `gradient_checkpointing=True`, `per_device_train_batch_size=1`–`2`, `grad_accum` as needed, sequential student runs).
3. Fallback: If RAM/VRAM becomes tight during experiments, step down to `SmolLM2-135M-Instruct` (`12fd25f77366fa6b3b4b768ec3050bf629380bac`).
