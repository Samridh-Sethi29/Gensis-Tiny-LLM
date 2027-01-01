# Student A (FictionalQA) — V5 Data Quality & Leakage Audit

## Source & Isolation
- **Official Dataset:** `jwkirchenbauer/fictionalqa` (revision `131cb74fdc3e601b5e896ed768ad9852ea35a8f9`)
- **Inputs:** `seeds.parquet` (100), `fictsheets.parquet` (100), `fictions.parquet` (1,500), `fict_qa.parquet` (7,500)
- **Strict Evaluation Isolation:** `participants/A/validation.parquet` (200 rows) is strictly evaluation-only. Only normalized question strings were used as a collision-avoidance blocklist (`270` candidate training questions excluded; expected/accepted answers were never read).

## Artifacts Generated
- [`data/processed/student_a/structured_facts.jsonl`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/data/processed/student_a/structured_facts.jsonl) — `2,818` unique canonical facts
- [`data/processed/student_a/packed_facts/blocks.jsonl`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/data/processed/student_a/packed_facts/blocks.jsonl) — `1,636` dense packed blocks × `256` tokens = **`418,816` tokens/epoch** (0% padding waste, 100% supervised)
- [`data/processed/student_a/teacher_qa.jsonl`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/data/processed/student_a/teacher_qa.jsonl) — `10,748` unique verified QA examples
- [`data/processed/student_a/dev_eval.jsonl`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/data/processed/student_a/dev_eval.jsonl) — `200` internal dev rows

## Audit Checks (`src/audit_ab_v5_data.py`)
| Check | Result | Status |
|---|---:|---|
| Unique train questions | 10,748 / 10,748 | PASS (0 duplicates) |
| Validation overlap with train | 0 / 200 | PASS |
| Validation overlap with internal dev | 0 / 200 | PASS |
| Train / internal dev overlap | 0 | PASS |
| Missing `source_ids` | 0 | PASS |
| Empty answers | 0 | PASS |
| Token length (`max_seq_len=256`) | mean `72.6`, max `110`, >256: `0` | PASS (0 truncation) |
| `UNKNOWN` share | `929` (`8.64%`) | Balanced |

## Question-Type Distribution (Train QA)
| Question Type | Count | Share |
|---|---:|---:|
| `paraphrased_recall` | 3,282 | 30.5% |
| `direct_recall` | 3,087 | 28.7% |
| `false_premise_correction` | 2,732 | 25.4% |
| `missing_information` (`UNKNOWN`) | 929 | 8.6% |
| `two_hop_reasoning` | 718 | 6.7% |
| **Total** | **10,748** | **100.0%** |

## FictionalQA-Specific Requirements Honored
- Preserves explicit fact-list year attachment questions (returns year ONLY if explicitly attached; `UNKNOWN` if no year is attached).
- Two-step `X` clue composition links facts inside the same `event_id` and supervises **only the second answer**.
- False-premise correction examples replace a year or entity value with a plausible wrong value and supervise **only the true corrected value**.
- Raw source audit JSON: [`reports/student_ab_data_quality_audit.json`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/student_ab_data_quality_audit.json).
