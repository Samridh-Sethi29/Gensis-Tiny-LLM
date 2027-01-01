# Neutron Star — Student C Overnight Final Summary

**Completed (UTC):** `2026-12-29`  
**Winning Checkpoint (Verified & Copied):** `models/student_c_overnight/final_best/` (`361,821,120` params, standalone unmerged BF16 safetensors)  
**Previous Best Checkpoint (Preserved, Untouched):** `models/student_c/exp_b_continued/epoch_plus_1/adapter/`

---

## 1. Ten-Point Summary

1. **What was wrong with the original approach:**
   - Phase 1 proved **`450 / 450` (100%)** of answerable practice facts were already in our structured corpus sheets. The pipeline had **0** evaluation extraction bugs.
   - The true bottlenecks were: (a) **LoRA `r=16` capacity bottleneck** (`8.68M` trainable params = 2.3% of model trying to store `26,973` arbitrary entity→value bindings), (b) **`reverse_recall` at `0 / 34` (0.0%)** due to awkward single phrasing, (c) narrow false-premise/two-hop template variety, and (d) poor **`UNKNOWN` calibration** under the asymmetric reward (`+1` correct / `0` safe abstain / `-0.125` wrong).
2. **What changes were made:**
   - Upgraded data pipeline (`src/build_overnight_dataset_c.py`): extracted `26,973` canonical facts (`structured_facts.jsonl`) and built **`78,268`** verified v3 QA rows (`teacher_qa.jsonl`) with natural reverse, direct, paraphrase, false-premise, and two-hop templates plus strictly typed `UNKNOWN`s (`269` prose false-UNKNOWNs rejected, `62` practice-question wording collisions avoided, **`0` practice answers read**, `0` duplicates).
   - Switched from LoRA `r=16` to **Full Fine-Tuning (`Adafactor`, BF16)** updating **all `361,821,120` parameters (`41.7×` more capacity!)** at `2,165 MiB` peak VRAM on RTX 4050 — keeping the final model **smaller** (`361.8M` vs `370.5M` unmerged LoRA).
   - Added **Experiment D** (`UNKNOWN`×2 calibration polish from `full_ft_v3/epoch_1` at `lr=1.5e-5`).
3. **Which experiments were executed:**
   - **Experiment C (`exp_c_full_ft_v3`):** Full FT `Adafactor` BF16, `lr=5e-5`, `2` epochs (`epoch_1` and `epoch_2` saved independently).
   - **Experiment D (`exp_d_full_ft_unk_cal`):** Continued Full FT from `epoch_1` with `--unknown-upsample 2`, `lr=1.5e-5`, `1` epoch.
   - **CPU Compliance Check:** 25-question smoke test under strict CPU-only, 4 threads, greedy decoding, max 64 tokens.
4. **Which experiments failed and why:**
   - Initial `exp_c_full_ft_v3` launch hit `OneCycleLR` requiring `cycle_momentum=False` for `Adafactor`; fixed immediately and completed cleanly.
   - `full_ft_v3/epoch_2` slightly regressed vs `epoch_1` (`10.00%` / `-0.0013` vs `10.60%` / `+0.0060`), confirming early stopping at epoch 1 was optimal.
5. **Best accuracy before vs after:** **`8.80%` (`44/500`) → `11.00%` (`55/500`)** (**`+2.20 pp` / `+25%` relative gain!**)
6. **Best official raw score before vs after:** **`-0.0145` (`0.00/20`) → `+0.0155` (`+0.31/20`)** (**`+0.0300` raw-score jump — first positive marks!**)
7. **Whether factual recall improved:**
   - **Best raw-score model (`exp_d_full_ft_unk_cal`):** Improved **overall accuracy** (`44 → 55`), **`UNKNOWN` recall** (`18/50 → 35/50`, **`70.0%`!**), and reduced wrong penalties (`410 → 378`), while trading `6` answerable hits (`26 → 20`) for `+17` `UNKNOWN` hits.
   - **Best answerable-recall model (tie/preserved):** `exp_b_continued/epoch_plus_2` (**`34/450`**) and `full_ft_v3/epoch_1` (**`27/450`** + `26/50` `UNKNOWN` = **`+0.0060`** positive raw score!).
8. **Which checkpoint should be used going forward:**
   - **Primary winner (best official score):** **`models/student_c_overnight/final_best/`** (`exp_d_full_ft_unk_cal`, `11.00%`, **`+0.0155` raw**, `0.31/20`, `361,821,120` params, `0.172 s/q` GPU).
   - **Balanced runner-up (also preserved):** `models/student_c_overnight/full_ft_v3/epoch_1/` (`10.60%`, `+0.0060` raw, `27/450` ans, `26/50` `UNKNOWN`).
9. **Remaining limitations:**
   - Exact answerable recall on arbitrary fictional facts is still `20–34 / 450` (`4.4–7.6%`) — factual memorization of `26,973` facts in 1–2 epochs at `lr=5e-5` is still under-converged.
   - Final GGUF/ONNX quantization (`≤ 600 MB`) has not been run yet (current BF16/FP32 safetensors is `723 MB`, easily shrinks to `~230–388 MB` at Q4/Q8!).
10. **Recommended next steps:**
    - Test **Full FT `CPT → SFT`** (`Adafactor` BF16, 2–3 epochs raw corpus CPT followed by v3 QA SFT + `UNKNOWN` calibration) — combining the factual-memory boost of CPT with Full FT's `41.7×` capacity!
    - Test higher learning rate / more epochs on **factual-only** Full FT (`lr=2e-4`–`3e-4` with AdamW-8bit or Adafactor) followed by a short calibrated `UNKNOWN` stage.
    - Quantize `final_best/` to GGUF Q4_K_M / Q8_0 and verify `≤ 600 MB` storage and `≤ 1.75 GiB` peak CPU RAM.
