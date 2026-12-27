# Neutron Star — Dataset C Training Representation & Quality Report (v2)

**Generated (UTC):** `2026-12-27`  
**Source:** `data/processed/elsewhere_atlas/corpus.parquet` (`90,111` passages, `usage_role='train_corpus'`)  
**Practice expected/accepted answers read:** **`NO` (question strings used solely as collision blocklist)**  
**Seed:** `42`

---

## 1. Training Artifacts

| Artifact | Rows | Purpose |
| :--- | ---: | :--- |
| `data/training/dataset_c/cpt_corpus.jsonl` | `90,111` | Raw passages for Experiment B CPT stage |
| `data/training/dataset_c/sft_verified_qa.jsonl` | `63,902` | **Identical** verified SFT set for Exp A & Exp B |
| `reports/unknown_audit_report.json` | `5,725` accepted | Full rejection/acceptance audit of typed `UNKNOWN` generation |

---

## 2. All 6 Official Question Types (Natural Corpus-Supported Counts)

| Question Type | Count | Share | Verification Method |
| :--- | ---: | ---: | :--- |
| `direct_recall` | `26,973` | `42.2%` | Verified deterministically from `corpus.parquet` |
| `paraphrased_recall` | `13,487` | `21.1%` | Verified deterministically from `corpus.parquet` |
| `reverse_recall` | `5,717` | `8.9%` | Verified deterministically from `corpus.parquet` |
| `two_hop_reasoning` | `6,000` | `9.4%` | Verified deterministically from `corpus.parquet` |
| `false_premise_correction` | `6,000` | `9.4%` | Verified deterministically from `corpus.parquet` |
| `missing_information` | `5,725` | `9.0%` | Verified deterministically from `corpus.parquet` |

- **Exact practice-question collisions avoided via rephrasing:** `11` (supporting facts preserved).
- **Typed entities classified (12-type ontology):** `2,997` / `2,997` (`0` untyped skipped for `UNKNOWN`).
- **UNKNOWN candidates evaluated / accepted / rejected (prose same-subject):** `5,994` / `5,725` / `269`.

---

## 3. Entity-Type Distribution (12 Discovered Schemas)

| Entity Type | Count |
| :--- | ---: |
| `person` | `699` |
| `city` | `400` |
| `organization` | `398` |
| `instrument` | `300` |
| `book` | `250` |
| `landmark` | `250` |
| `expedition` | `200` |
| `region` | `150` |
| `dish` | `120` |
| `festival` | `100` |
| `tradition` | `80` |
| `country` | `50` |
