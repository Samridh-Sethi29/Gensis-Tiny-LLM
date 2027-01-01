# Student B (RepLiQA `repliqa_0` ONLY) — V5 Training Report

## Overview
- **Student Model:** `HuggingFaceTB/SmolLM2-360M-Instruct` (revision `a10cc1512eabd3dde888204e902eca88bddb4951`)
- **Total Parameters:** `361,821,120` (100% trained, Full Fine-Tuning; ≤ 500M cap compliant)
- **Dataset:** Official `ServiceNow/repliqa`, **`repliqa_0` ONLY** (`3,591` unique documents, `17,955` title-linked QA pairs; `repliqa_1`..`repliqa_4` completely excluded; independent from Students A and C)
- **Validation Isolation:** `participants/B/validation.parquet` (200 rows) strictly evaluation-only (`0` overlap; `80` normalized question collisions excluded during QA generation; answers never read)
- **Winning Checkpoint:** [`models/student_b/final_best/`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/models/student_b/final_best/) (copied from `models/student_b_v5/stage2_sft/epoch_2`)

## Two-Stage V5 Training Pipeline

### Stage 1 — Sequence-Packed Factual Injection (`scripts/train_packed_blocks.py`)
- **Data:** [`data/processed/student_b/packed_facts/blocks.jsonl`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/data/processed/student_b/packed_facts/blocks.jsonl) — `21,913` blocks × `256` tokens = `5,609,728` tokens/epoch (`0%` padding waste, `100%` supervised; article titles preserved on every document and QA line)
- **Optimizer & Precision:** `Adafactor`, `BF16`, `OneCycleLR(cycle_momentum=False)`, `activation_checkpointing=True`
- **Hyperparameters:** `epochs=3`, `lr=3e-4`, `batch_size=8`, `grad_accum=2` (eff. batch `16`), `seed=42`
- **Training Metrics:** `4,110` steps (`1,370`/ep), avg loss `1.8458`, final logged loss `1.422` (epoch `2.993`), peak VRAM **`2,726.1 MiB`**, process RSS `1.46 GiB`, elapsed **`4,434.8s` (`1h 13m 54s`)**
- **Checkpoints Saved:** `models/student_b_v5/stage1_packed/epoch_1`, `epoch_2`, `epoch_3`

### Stage 2 — Title-Anchored ChatML QA SFT (`scripts/train_full_ft_overnight.py`)
- **Init:** `models/student_b_v5/stage1_packed/epoch_3`
- **Data:** [`data/processed/student_b/teacher_qa.jsonl`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/data/processed/student_b/teacher_qa.jsonl) — `25,520` unique verified `repliqa_0` QA rows (`direct_recall: 13,988`, `paraphrased_recall: 7,028`, `missing_information: 3,722`, `false_premise_correction: 782`)
- **Tokenization:** `non_pad=3,559,299`/ep, `supervised=442,529`/ep, `truncated=0`, `prefix_mismatch=0`
- **Hyperparameters:** `epochs=2`, `lr=8e-5`, `batch_size=16`, `grad_accum=1`, `max_seq_len=256`, `seed=42`
- **Training Metrics:** `3,190` steps, avg loss `0.7188`, epoch 1 loss `0.7934`, epoch 2 final logged loss **`0.4832`**, peak VRAM **`2,815.2 MiB`**, process RSS `1.20 GiB`, elapsed **`2,532.4s` (`42m 12s`)**
- **Checkpoints Saved:** `models/student_b_v5/stage2_sft/epoch_1`, `models/student_b_v5/stage2_sft/epoch_2`

## Resource & Compliance Summary
- **Total Training Time:** `1h 56m 07s` (`6,967.2s`)
- **Peak GPU VRAM:** `2,815.2 MiB` / `6,141 MiB` (RTX 4050 Laptop GPU)
- **Model File Size (BF16 safetensors):** `723.7 MB` (`361,821,120` params; ready for Q4/Q8 quantization well under the `600 MB` cap)
- **Loss Curves:** [`reports/figures/student_b_stage1_packed_loss.png`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/figures/student_b_stage1_packed_loss.png), [`reports/figures/student_b_stage2_sft_loss.png`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/figures/student_b_stage2_sft_loss.png)
- **Logs:** [`logs/student_b_stage1_packed.log`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/logs/student_b_stage1_packed.log), [`logs/student_b_stage2_sft.log`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/logs/student_b_stage2_sft.log)
