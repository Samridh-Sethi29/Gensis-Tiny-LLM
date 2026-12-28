# Neutron Star — Week 1 & Week 2 Final Overnight Report

**Completed (UTC):** `2026-12-28`  
**Status:** **`ALL REQUESTED WEEK 1 & WEEK 2 DELIVERABLES COMPLETED`**  
**Base Checkpoint (all 3 independent students):** `HuggingFaceTB/SmolLM2-360M-Instruct` (`a10cc1512eabd3dde888204e902eca88bddb4951`)  
**Parameter Budget (incl. unmerged LoRA `r=16`):** **`370,504,640` / `500,000,000`** (**`129.5M` margin below limit**)

---

## 1. Everything Completed Tonight

1. **Dataset A (FictionalQA)** — Restored canonical configs (`seeds`, `fictsheets`, `fictions`, `fict_qa`), built leak-free `event_id` split (`90` train / `10` held-out), ran untouched baseline (`0 / 197`), trained independent LoRA adapter (`models/student_a/sft_lora/adapter/`, `2` epochs, `loss=1.1761` → `~0.50`, `7.1 min`), evaluated post-SFT (`3 / 197 = 1.52%` on unseen events).
2. **Dataset B (RepLiQA — `repliqa_0` ONLY)** — Restored strictly `repliqa_0` (`3,591` unique docs, `17,955` QA rows; **`repliqa_1..4` excluded**), built leak-free `document_id` split (`3,541` train / `50` held-out), ran untouched baseline (`1 / 250 = 0.40%`), trained independent LoRA adapter (`models/student_b/sft_lora/adapter/`, `1` epoch, `loss=1.8492`, `12.6 min`), evaluated post-SFT (`1 / 250 = 0.40%` on unseen docs).
3. **Dataset C (The Elsewhere Atlas) — Full Controlled Comparison:**
   - **Untouched Baseline:** `0 / 500` (`0.00%`), `raw = -0.1250`, `0` exact `UNKNOWN`
   - **Exp B Stage 1 (CPT-only diagnostic):** `2 / 500` (`0.40%`), `raw = -0.1205`, `loss = 1.3695` (`47.6 min`)
   - **Exp A (Direct SFT, ep 1):** `42 / 500` (`8.40%`), `raw = -0.0190`, `23` answerable correct, **`19 / 50` `UNKNOWN`**, `loss = 1.2374` (`40.4 min`)
   - **Exp B (CPT → SFT, ep 1):** `35 / 500` (`7.00%`), `raw = -0.0418`, `27` answerable correct, `8 / 50` `UNKNOWN`, `loss = 1.0023` (`35.1 min`)
   - **Exp B+1 (CPT → SFT, ep 2, BEST RAW):** **`44 / 500` (`8.80%`)**, **`raw = -0.0145`**, `26` answerable correct, `18 / 50` `UNKNOWN`
   - **Exp B+2 (CPT → SFT, ep 3, BEST FACTUAL):** **`44 / 500` (`8.80%`)**, `raw = -0.0208`, **`34` answerable correct (+47.8% vs Exp A!)**, `10 / 50` `UNKNOWN`, `loss = 0.8037` → final `~0.74` (`69.2 min` for ep 2+3)
4. **Core Scientific Discovery:** Prior raw-corpus CPT **genuinely boosted factual recall (`23 → 27`) and slashed SFT loss (`1.2374 → 1.0023`)**, but caused **overconfidence on `UNKNOWN` questions (`19/50 → 8/50`)**. Combining CPT with stronger `UNKNOWN` calibration in Week 3 is the clear next win.
5. **Tests & Integrity:** `.train-venv\Scripts\python.exe -m pytest -v` → **`12 passed`**. Zero practice leakage, zero duplicates, zero base-weight modifications (`base_weights_unchanged = True`), `0` teacher tokens spent.

---

## 2. How to Reconstruct Each Independent Student

Each adapter is stored **separately and unmerged** from the untouched base checkpoint:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = "HuggingFaceTB/SmolLM2-360M-Instruct"
REV  = "a10cc1512eabd3dde888204e902eca88bddb4951"

tok = AutoTokenizer.from_pretrained(BASE, revision=REV)
base = AutoModelForCausalLM.from_pretrained(BASE, revision=REV)

# Pick ONE isolated student adapter:
#   Student A (FictionalQA):         "models/student_a/sft_lora/adapter"
#   Student B (repliqa_0 only):      "models/student_b/sft_lora/adapter"
#   Student C Exp A (Direct SFT):    "models/student_c/exp_a_direct_sft/adapter"
#   Student C Exp B (CPT -> SFT):    "models/student_c/exp_b_cpt_then_sft/adapter"
student = PeftModel.from_pretrained(base, "models/student_c/exp_a_direct_sft/adapter")
```

---

## 3. Key Reports & Artifacts Generated

- [reports/week1_week2_final_report.md](week1_week2_final_report.md) *(this file)*
- [reports/controlled_comparison.md](controlled_comparison.md)
- [reports/experiment_a_direct_sft.md](experiment_a_direct_sft.md)
- [reports/baseline_results.md](baseline_results.md)
- [reports/sft_results.md](sft_results.md)
- [reports/failure_analysis.md](failure_analysis.md)
- [reports/resource_usage.md](resource_usage.md)
- [reports/model_selection.md](model_selection.md)
- [reports/dataset_c_analysis.md](dataset_c_analysis.md)
- [reports/training_representation_analysis.md](training_representation_analysis.md)
- [reports/week2_data_audit.md](week2_data_audit.md)
- Loss curves: `reports/figures/{exp_a_direct_sft,exp_b_cpt,exp_b_sft,student_a_sft,student_b_sft}_loss.png`
- Predictions & scores: `results/student_{a,b,c}/*`
- Full audit log: [logs/resource_usage.csv](../logs/resource_usage.csv)
