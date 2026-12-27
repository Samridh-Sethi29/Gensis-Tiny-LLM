<<<<<<< HEAD
# Genesis 2.0 — Neutron Star (Tiny LLM)

Team research workspace for **Genesis 2.0: Neutron Star** — training three independent, offline, CPU-runnable language models (≤ 500M parameters each) that answer questions solely from knowledge learned in their weights.

## Team & Roles

| Member | GitHub | Primary Role | Responsibilities |
|---|---|---|---|
| Member 1 | @Samridh-Sethi29 | _TBD (e.g. Training & Models)_ | Model selection, SFT/LoRA pipeline, token counting, export checks |
| Member 2 | _TBD_ | _TBD (e.g. Data & EDA)_ | Official dataset exploration, source ID tracking, data formatting |
| Member 3 | _TBD_ | _TBD (e.g. Evaluation & Logging)_ | Closed-book eval pipeline, baseline runs, `CHECKS.md`, `resource_log.csv` |

*(Update roles once confirmed. For a 2-person team, split Evaluation & Logging between both members.)*

## Hard Constraints (Confirm Discrepancies With Organizers)

| Constraint | Parent Poster | Week 1 Brief | Safe Target |
|---|---|---|---|
| Learned parameters | ≤ 500M | ≤ 500M (incl. unmerged adapters) | ≤ 500M |
| Model storage (per quantized GGUF/ONNX) | ≤ 350 MB | ≤ 600 MB (600,000,000 bytes) | **≤ 350 MB** until confirmed |
| Peak CPU inference RAM | ≤ 1.5 GiB | ≤ 1.75 GiB (1,792 MiB) | **≤ 1.5 GiB** until confirmed |
| Inference mode | Offline, CPU-only | Offline, CPU-only, closed-book | No RAG / tools / external lookup |

## Whole-Event Token Budgets (Non-Transferable)

- **Student A (`FictionalQA`):** 10,000,000 non-padding student training tokens
- **Student B (`RepLiQA`):** 15,000,000 non-padding student training tokens
- **Student C (`Genesis Knowledge Corpus`):** 35,000,000 non-padding student training tokens
- **Shared Teacher (proposed `Qwen2.5-7B-Instruct`):** 2,000,000 total input + output tokens per team
- Counts include **prompts, targets, repeated epochs, and failed training runs**. Eval-only tokens are excluded.

## Model Independence Rule

- Same untouched base checkpoint, code, and general methods **are allowed** across all three students.
- **Never** share dataset-trained weights, adapters, or examples across `student_a`, `student_b`, and `student_c`.
- **Only** use official organizer-released datasets. Do not download public copies of FictionalQA/RepLiQA to train on.
- Obtain organizer **approval for exact model revisions** before training.

## Repository Structure

```text
.
├── configs/base_config.yaml        # Reproducible seed, model revision, budgets, gen settings
├── data/
│   ├── dataset_a/                  # Gitignored — official FictionalQA release only
│   ├── dataset_b/                  # Gitignored — official RepLiQA release only
│   └── dataset_c/                  # Gitignored — official Genesis Knowledge Corpus only
├── logs/resource_log.csv           # Every training/teacher run (incl. failed runs)
├── notes/
│   ├── model_comparison.md         # Candidate <500M checkpoints & export notes
│   ├── dataset_exploration.md      # Week 1 Step 2 EDA notes (pending official releases)
│   └── research_plan.md            # Week 1 Step 6 next-experiment plan
├── outputs/
│   ├── student_a/                  # Gitignored — isolated outputs for Student A
│   ├── student_b/                  # Gitignored — isolated outputs for Student B
│   └── student_c/                  # Gitignored — isolated outputs for Student C
├── scripts/
│   ├── check_env.py                # Hardware, OS, Python & library version snapshot
│   ├── infer_local.py              # Local inference smoke test with RAM & latency tracking
│   ├── explore_dataset.py          # Dataset format, token counts, length dist & dup checks
│   ├── eval_closed_book.py         # Closed-book evaluator (preliminary checker)
│   └── train_sft.py                # SFT/LoRA pilot script with token counting & fail logging
├── CHECKS.md                       # Independent teammate verification log
└── requirements.txt                # Dependencies (pin exact versions via pip freeze)
```

## Setup Instructions (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/check_env.py --out logs/env_local.json
```

### Linux / macOS / Colab / Kaggle

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/check_env.py --out logs/env_snapshot.json
```

*(After installing into your environment, run `pip freeze > requirements.lock.txt` and commit it so everyone reproduces identical versions.)*

## Week 1 Quickstart Commands

```powershell
# 1. Environment snapshot (M1)
python scripts/check_env.py --out logs/env_local.json

# 2. Local inference smoke test (M1)
python scripts/infer_local.py --model HuggingFaceTB/SmolLM2-135M --prompt "The capital of France is" --max-new-tokens 20 --seed 42

# 3. Explore an official released dataset (M2)
python scripts/explore_dataset.py --input data/dataset_a/train.jsonl --tokenizer HuggingFaceTB/SmolLM2-135M --out notes/eda_dataset_a.json

# 4. Closed-book baseline evaluation (M2)
python scripts/eval_closed_book.py --model HuggingFaceTB/SmolLM2-135M --questions data/dataset_a/practice_eval.jsonl --out outputs/student_a/baseline_eval.jsonl --corpus A

# 5. Pilot SFT dry-run token count (M3 — always dry-run first!)
python scripts/train_sft.py --model HuggingFaceTB/SmolLM2-135M --train-file data/dataset_a/pilot_train.jsonl --corpus A --output-dir outputs/student_a/pilot_sft --dry-run
```

## Week 1 Milestone Tracker

- [ ] **M1 / Day 2 — Setup & direction:** Repo structure, roles, pinned env, candidate models, local inference smoke test, `CHECKS.md` entries.
- [ ] **M2 / Day 4 — Data & baseline:** Official dataset EDA, tokenizer stats, eval script verified, untouched base-model baselines (pending unreleased corpora marked explicitly).
- [ ] **M3 / Day 7 — Working experiment:** One small SFT pilot on approved corpus/revision, before/after eval, failure analysis, `resource_log.csv` updated, `notes/research_plan.md` completed.
=======
# Neutron Star — Week 1: Dataset Inspection & Preprocessing

Week 1 data engineering pipeline for **Project Neutron Star** (preparing three independent ≤500M-parameter, ≤600 MB GGUF/ONNX, CPU-only offline student models—with **no training, distillation, synthetic QA generation, or evaluation implemented yet**).

## Datasets Covered

- **Dataset A — FictionalQA:** [`jwkirchenbauer/fictionalqa`](https://huggingface.co/datasets/jwkirchenbauer/fictionalqa) (revision `131cb74fdc3e601b5e896ed768ad9852ea35a8f9`)
  - 8 configurations (`seeds`, `fictsheets`, `fictions`, `fict_qa`, `blind_answer_attempts`, `informed_answer_attempts`, `gend_mcq_w_grades_03-01-26`, `joined_qa`)
- **Dataset B — RepLiQA:** [`ServiceNow/repliqa`](https://huggingface.co/datasets/ServiceNow/repliqa) (revision `bc880adc948fd3a70d5f8b2b3a1d1ee90d820dbd`)
  - 5 official splits (`repliqa_0` .. `repliqa_4`), totaling `89,770` QA records across `17,954` unique documents
- **Dataset C — Genesis Knowledge Corpus:** `UNRELEASED` (intentionally excluded; do not download or substitute)

## Project Structure

```text
.
├── configs/week1_config.yaml     # Reproducible configuration, dataset IDs, seed=42
├── data/
│   ├── raw/                      # Gitignored raw cache placeholder
│   ├── processed/                # Canonical deduplicated/normalized Parquet tables (gitignored)
│   └── samples/                  # 10-record JSONL samples per config/split
├── logs/
│   └── resource_usage.csv        # Token budget, VRAM, and experiment audit log
├── reports/
│   ├── dataset_inventory.md      # Full schema, counts, samples, and representation analysis
│   ├── dataset_stats.json        # Machine-readable provenance, validation, and statistics
│   ├── data_quality_report.md    # Anomalies, unanswerables, duplicates, and env record
│   ├── model_selection.md        # Stage A candidate comparison & organizer approval gate
│   ├── hardware_report.md        # Stage A live GPU, RAM, disk, and training stack readiness
│   └── figures/                  # Document character-length histograms
├── src/
│   ├── data_loading.py           # HF streaming loader & provenance metadata fetcher
│   ├── data_validation.py        # Schema, null, duplicate, unanswerable, and anomaly checks
│   ├── preprocessing.py          # Non-destructive normalization preserving raw_* & IDs
│   ├── statistics.py             # Quantiles, counts, and length histograms
│   ├── tokenization.py           # Reusable tokenizer interface (pending student checkpoint)
│   ├── run_week1_pipeline.py     # End-to-end streaming pipeline runner
│   └── check_train_env.py        # Stage B CUDA, BF16, VRAM, and RAM verification script
├── tests/test_pipeline.py        # Unit tests for validation, preprocessing, and integrity
├── CHECKS.md                     # Independent verification commands and expected results
├── requirements.txt              # Pinned CPU-only data processing dependencies (.venv)
└── requirements-train.txt        # Pinned CUDA training dependencies (.train-venv)
```

## Quickstart (Windows PowerShell)

```powershell
# 1. Create and activate isolated virtual environment (Python 3.12+)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned CPU-only data dependencies
pip install -r requirements.txt

# 3. Run verification tests
python -m pytest -v

# 4. Run full streaming inspection and preprocessing pipeline
python -m src.run_week1_pipeline --config configs/week1_config.yaml
```
>>>>>>> origin/week-1
