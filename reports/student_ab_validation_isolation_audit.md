# Neutron Star — Student A & Student B Validation Isolation Audit

**Date (UTC):** `2027-01-01`  
**Evaluator Files Located:**
- `C:\Users\shiva\Tiny llm\participants\A\validation.parquet` (`200` rows, `20` `UNKNOWN` = `10.0%`, IDs `A-validation-0000`..`0199`)
- `C:\Users\shiva\Tiny llm\participants\B\validation.parquet` (`200` rows, `30` `UNKNOWN` = `15.0%`, IDs `B-validation-0000`..`0199`)
- `C:\Users\shiva\Tiny llm\participants\score.py` (unmodified official scorer; verified `pyarrow` available in `.train-venv`)
- `C:\Users\shiva\Tiny llm\participants\README.md`

## Isolation Guarantees Enforced
1. **Training data sources ONLY:**
   - **Student A:** `data/processed/fictionalqa/{seeds,fictsheets,fictions,fict_qa}.parquet` (`jwkirchenbauer/fictionalqa`, rev `131cb74fdc3e601b5e896ed768ad9852ea35a8f9`).
   - **Student B:** `data/processed/repliqa/repliqa_0_{documents,qa}.parquet` (`ServiceNow/repliqa`, rev `bc880adc948fd3a70d5f8b2b3a1d1ee90d820dbd`, **`repliqa_0` ONLY** — zero rows from `repliqa_1..4`).
2. **Validation files NEVER enter training:**
   - Expected answers and accepted answers from `A/validation.parquet` and `B/validation.parquet` are **never** read by any data-building or training script.
   - Only normalized question strings are checked as a collision-avoidance blocklist (exact overlap verified `0`).
3. **Evaluator sends ONLY question text:**
   - `scripts/eval_participants.py` sends strictly the `question` string wrapped in the official prompt & ChatML template — never `question_id`, `expected_answer`, `accepted_answers`, or source documents.
4. **Student independence:**
   - Student A and Student B each start from a fresh copy of the untouched approved base checkpoint (`HuggingFaceTB/SmolLM2-360M-Instruct`, `a10cc1512eabd3dde888204e902eca88bddb4951`). Zero data, weights, or checkpoints are shared across A, B, or C.
