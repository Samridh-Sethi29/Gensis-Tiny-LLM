# Genesis 2.0 — Neutron Star (Tiny LLM)

Team research workspace for **Project Neutron Star** — training three independent, offline, CPU-only closed-book student language models (`≤ 500M` learned parameters incl. unmerged adapters, `≤ 600 MB` quantized GGUF/ONNX, `≤ 1.75 GiB` peak CPU inference RAM) that answer questions solely from knowledge stored in their weights.

## Team & Roles

| Member | GitHub | Primary Role | Responsibilities |
|---|---|---|---|
| Member 1 | @Samridh-Sethi29 | _TBD (e.g. Training & Models)_ | Model selection, SFT/CPT/LoRA pipeline, export checks |
| Member 2 | _TBD_ | _TBD (e.g. Data & EDA)_ | Official dataset exploration, source ID tracking, data formatting |
| Member 3 | _TBD_ | _TBD (e.g. Evaluation & Logging)_ | Closed-book eval pipeline, baseline runs, `CHECKS.md`, `resource_usage.csv` |

## Datasets Covered (Week 2 Rules)

- **Student A — FictionalQA:** [`jwkirchenbauer/fictionalqa`](https://huggingface.co/datasets/jwkirchenbauer/fictionalqa) (revision `131cb74fdc3e601b5e896ed768ad9852ea35a8f9`)
  - Canonical configs: `seeds`, `fictsheets`, `fictions`, `fict_qa` (do not blindly merge derived configs like `joined_qa`).
- **Student B — RepLiQA:** [`ServiceNow/repliqa`](https://huggingface.co/datasets/ServiceNow/repliqa) (revision `bc880adc948fd3a70d5f8b2b3a1d1ee90d820dbd`)
  - **Week 2 Rule:** Use **`repliqa_0` ONLY** for new training (`3,591` unique docs, `17,955` QA pairs). Do not train on `repliqa_1..4`.
- **Student C — The Elsewhere Atlas:** [`aayush-decoder/elsewhere-atlas`](https://huggingface.co/datasets/aayush-decoder/elsewhere-atlas) (revision `bd3c73996a32b8da0d136e2117def52665621cdd`)
  - `corpus` (`90,111` passages) — **training ONLY**.
  - `practice` (`500` questions) — **local evaluation ONLY** (never train or generate teacher prompts from these).

## Week 2 Constraints (Supersedes Conflicting Week 1 Token Limits)

- **Training budgets:** No limit on student training tokens, teacher tokens, GPU training time, or teacher parameter count.
- **Hard deployment caps:**
  - Learned parameters: `≤ 500,000,000` (including unmerged adapters).
  - Quantized GGUF/ONNX size: `≤ 600 MB` (`600,000,000` bytes).
  - Peak CPU inference RAM: `≤ 1.75 GiB` (`1,792 MiB`).
  - Final inference: CPU-only, offline, closed-book (4 threads, 1,024 ctx, greedy decoding, max 64 new tokens, 30s/question).
- **Model independence:** Never share dataset-trained weights, adapters, or examples across `student_a`, `student_b`, and `student_c`.
- **Approval gate:** Confirm exact model revision approval with organizers before starting full training.

## Repository Structure

```text
.
├── configs/
│   ├── base_config.yaml              # Week 1 baseline defaults
│   ├── week1_config.yaml             # Week 1 preprocessing config
│   ├── week2_config.yaml             # Week 2 single source of truth
│   ├── exp_c_direct_sft.yaml         # Dataset C Experiment A: Direct SFT
│   └── exp_c_cpt_then_sft.yaml       # Dataset C Experiment B: CPT -> SFT
├── data/
│   ├── raw/                          # Gitignored raw downloaded artifacts
│   ├── processed/                    # Gitignored canonical Parquet tables
│   └── samples/                      # Small corpus-only JSONL inspection samples
├── logs/                             # Training logs, resource CSVs, conflict backups
├── models/                           # Gitignored student checkpoints & adapters
├── reports/                          # Inventory, analysis, model selection, hardware & results
├── results/                          # Predictions & official scorer outputs
├── scripts/                          # Reusable CLI evaluation/training/inference scripts
├── src/                              # Core data loading, validation, preprocessing & pipelines
├── tests/                            # Automated unit and integrity tests
├── CHECKS.md                         # Independent verification log & commands
├── requirements.txt                  # Pinned CPU-only data-processing dependencies (.venv)
└── requirements-train.txt            # Pinned CUDA training dependencies (.train-venv)
```

## Quickstart (Windows PowerShell)

```powershell
# CPU data-processing checks
python -m pytest -v

# Restore Dataset C (Elsewhere Atlas) Parquet tables
python -m src.prepare_dataset_c

# Isolated CUDA training environment
python -m venv .train-venv
.\.train-venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-train.txt
.\.train-venv\Scripts\python.exe -m src.check_train_env
```
