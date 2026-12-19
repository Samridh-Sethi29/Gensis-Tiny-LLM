# Independent Verification Log (`CHECKS.md`)

> Rule (Week 1 Step 1): **Each teammate must independently verify at least one result** (environment check, local inference run, EDA stat, baseline evaluation, or pilot experiment) and record it below.

## Format

Copy a row per verification run:

| Check ID | Date (UTC/IST) | Teammate | Git Commit | Hardware (CPU/GPU/RAM) | What Was Verified | Exact Command | Observed Result | Status |
|---|---|---|---|---|---|---|---|---|
| CHK-001 | _YYYY-MM-DD_ | _@handle_ | _short-sha_ | _e.g. 16-core CPU, 16 GiB RAM_ | Environment snapshot (`check_env.py`) | `python scripts/check_env.py` | _pending_ | PENDING |
| CHK-002 | _YYYY-MM-DD_ | _@handle_ | _short-sha_ | _e.g. 16-core CPU, 16 GiB RAM_ | Local inference smoke test (`SmolLM2-135M`) | `python scripts/infer_local.py --model HuggingFaceTB/SmolLM2-135M --seed 42` | _pending_ | PENDING |
| CHK-003 | _YYYY-MM-DD_ | _@handle_ | _short-sha_ | _e.g. Colab T4 / local CPU_ | Closed-book eval script dry check | _cmd_ | _pending_ | PENDING |

## Notes & Discrepancies

- Record any differences in output text, latency, peak RAM, or library versions across machines here.
- Also track organizer confirmations here (e.g., 350 MB vs 600 MB disk cap, 1.5 GiB vs 1.75 GiB RAM cap, approved model revisions, official token limits).
