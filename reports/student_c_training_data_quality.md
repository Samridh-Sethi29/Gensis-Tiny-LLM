# Neutron Star — Student C Overnight Training Data Quality Report (v3)

**Generated (UTC):** `2026-12-29`  
**Source:** `data/processed/elsewhere_atlas/corpus.parquet` (`90,111` passages, `train_corpus` only)  
**External APIs / Paid Teachers Used:** `NONE` (100% local deterministic corpus-verified extraction)  
**Practice Answers Read:** **`NO`** (`question` strings used solely as collision blocklist; `collisions_avoided=62`)

## 1. Files Produced

- `data/processed/student_c_overnight/structured_facts.jsonl` — **`26,973`** deduplicated facts (`5,718` reverse-unique)
- `data/processed/student_c_overnight/pilot_verified_qa.jsonl` — **`200`** pilot QA rows for spot-checking
- `data/processed/student_c_overnight/teacher_qa.jsonl` — **`78,268`** verified v3 training QA rows
- `data/processed/student_c_overnight/dev_eval.jsonl` — **`250`** held-out internal dev set (never trained on)

## 2. v3 Training QA Breakdown

| Question Type | Count | Share | Upgrade vs v2 |
| :--- | ---: | ---: | :--- |
| `direct_recall` | `26,913` | `34.4%` | Natural attribute-specific phrasing (e.g. `In which year was X born?`) |
| `paraphrased_recall` | `20,053` | `25.6%` | 75% coverage (up from 50%) with 5 diverse templates |
| `reverse_recall` | `5,682` | `7.3%` | Natural reverse templates (fixing `0/34 = 0.0%`!) |
| `two_hop_reasoning` | `9,970` | `12.7%` | 10,000 verified joins (up from 6,000) with 3 templates |
| `false_premise_correction` | `9,970` | `12.7%` | 10,000 verified corrections (up from 6,000) with 4 natural templates |
| `missing_information` | `5,680` | `7.3%` | 12-type ontology + full-corpus prose check + natural phrasing |

- **`UNKNOWN` prose rejections (prevented false UNKNOWNs):** `269`
- **Exact practice-question collisions avoided:** `62`
