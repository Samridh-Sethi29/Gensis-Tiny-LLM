# Student A (FictionalQA) — V5 Training Report

## Overview
- **Student Model:** `HuggingFaceTB/SmolLM2-360M-Instruct` (revision `a10cc1512eabd3dde888204e902eca88bddb4951`)
- **Total Parameters:** `361,821,120` (100% trained, Full Fine-Tuning; ≤ 500M cap compliant)
- **Dataset:** Official `jwkirchenbauer/fictionalqa` (`100` events, `fictsheets`, `seeds`, `fict_qa`, `fictions`; completely independent from Students B and C)
- **Validation Isolation:** `participants/A/validation.parquet` (200 rows) strictly evaluation-only (`0` overlap; `270` normalized question collisions excluded during QA generation; answers never read)
- **Winning Checkpoint:** [`models/student_a/final_best/`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/models/student_a/final_best/) (copied from `models/student_a_v5/stage2_sft/epoch_2`)

## Two-Stage V5 Training Pipeline

### Stage 1 — Sequence-Packed Factual Injection (`scripts/train_packed_blocks.py`)
- **Data:** [`data/processed/student_a/packed_facts/blocks.jsonl`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/data/processed/student_a/packed_facts/blocks.jsonl) — `1,636` blocks × `256` tokens = `418,816` tokens/epoch (`0%` padding waste, `100%` supervised)
- **Optimizer & Precision:** `Adafactor`, `BF16`, `OneCycleLR(cycle_momentum=False)`, `activation_checkpointing=True`
- **Hyperparameters:** `epochs=16`, `lr=3e-4`, `batch_size=8`, `grad_accum=2` (eff. batch `16`), `seed=42`
- **Training Metrics:** `1,648` steps (`103`/ep), avg loss `0.3536`, final logged loss **`0.0223`** (epoch `15.54`), peak VRAM **`2,726.1 MiB`**, elapsed **`1,756.7s` (`29m 16s`)**
- **Checkpoints Saved:** `models/student_a_v5/stage1_packed/epoch_8`, `models/student_a_v5/stage1_packed/epoch_16`

### Stage 2 — Diverse ChatML QA SFT (`scripts/train_full_ft_overnight.py`)
- **Init:** `models/student_a_v5/stage1_packed/epoch_16`
- **Data:** [`data/processed/student_a/teacher_qa.jsonl`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/data/processed/student_a/teacher_qa.jsonl) — `10,748` unique verified QA rows (`paraphrased_recall: 3,282`, `direct_recall: 3,087`, `false_premise_correction: 2,732`, `missing_information: 929`, `two_hop_reasoning: 718`)
- **Tokenization:** `non_pad=1,126,626`/ep, `supervised=65,309`/ep, `truncated=0`, `prefix_mismatch=0`
- **Hyperparameters:** `epochs=2`, `lr=8e-5`, `batch_size=16`, `grad_accum=1`, `max_seq_len=256`, `seed=42`
- **Training Metrics:** `1,344` steps, avg loss `0.1925`, epoch 1 loss `0.0956`, epoch 2 loss **`0.0373`**, peak VRAM **`2,169.0 MiB`**, process RSS `0.87 GiB`, elapsed **`1,035.2s` (`17m 15s`)**
- **Checkpoints Saved:** `models/student_a_v5/stage2_sft/epoch_1`, `models/student_a_v5/stage2_sft/epoch_2`

## Resource & Compliance Summary
- **Total Training Time:** `46m 31s` (`2,791.9s`)
- **Peak GPU VRAM:** `2,726.1 MiB` / `6,141 MiB` (RTX 4050 Laptop GPU)
- **Model File Size (BF16 safetensors):** `723.7 MB` (`361,821,120` params; ready for Q4/Q8 quantization well under the `600 MB` cap)
- **Loss Curves:** [`reports/figures/student_a_stage1_packed_loss.png`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/figures/student_a_stage1_packed_loss.png), [`reports/figures/student_a_stage2_sft_loss.png`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/figures/student_a_stage2_sft_loss.png)
- **Logs:** [`logs/student_a_stage1_packed.log`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/logs/student_a_stage1_packed.log), [`logs/student_a_stage2_sft.log`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/logs/student_a_stage2_sft.log)
