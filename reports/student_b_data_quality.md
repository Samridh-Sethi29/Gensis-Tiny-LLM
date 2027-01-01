# Student B (RepLiQA `repliqa_0` ONLY) — V5 Data Quality & Leakage Audit

## Source & Isolation
- **Official Dataset:** `ServiceNow/repliqa` (revision `bc880adc948fd3a70d5f8b2b3a1d1ee90d820dbd`)
- **Permitted Split ONLY:** **`repliqa_0`** (`repliqa_1`, `repliqa_2`, `repliqa_3`, `repliqa_4` completely excluded; verified `repliqa_source_splits == ["repliqa_0"]`)
- **Inputs:** `repliqa_0_documents.parquet` (3,591 unique docs), `repliqa_0_qa.parquet` (17,955 QA pairs)
- **Strict Evaluation Isolation:** `participants/B/validation.parquet` (200 rows) is strictly evaluation-only. Only normalized question strings were used as a collision-avoidance blocklist (`80` candidate training questions excluded; expected/accepted answers were never read).

## Artifacts Generated
- [`data/processed/student_b/structured_facts.jsonl`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/data/processed/student_b/structured_facts.jsonl) — `17,955` title-linked facts
- [`data/processed/student_b/packed_facts/blocks.jsonl`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/data/processed/student_b/packed_facts/blocks.jsonl) — `21,913` dense packed blocks × `256` tokens = **`5,609,728` tokens/epoch** (0% padding waste, 100% supervised)
- [`data/processed/student_b/teacher_qa.jsonl`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/data/processed/student_b/teacher_qa.jsonl) — `25,520` unique title-anchored verified QA examples
- [`data/processed/student_b/dev_eval.jsonl`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/data/processed/student_b/dev_eval.jsonl) — `250` internal dev rows

## Audit Checks (`src/audit_ab_v5_data.py`)
| Check | Result | Status |
|---|---:|---|
| Allowed split verification | `["repliqa_0"]` | PASS |
| Unique train questions | 25,520 / 25,520 | PASS (0 duplicates) |
| Validation overlap with train | 0 / 200 | PASS |
| Validation overlap with internal dev | 0 / 200 | PASS |
| Train / internal dev overlap | 0 | PASS |
| Missing `source_ids` | 0 | PASS |
| Empty answers | 0 | PASS |
| Token length (`max_seq_len=256`) | mean `107.3`, max `176`, >256: `0` | PASS (0 truncation) |
| `UNKNOWN` share | `3,722` (`14.58%`) | Balanced |

## Question-Type Distribution (Train QA)
| Question Type | Count | Share |
|---|---:|---:|
| `direct_recall` | 13,988 | 54.8% |
| `paraphrased_recall` | 7,028 | 27.5% |
| `missing_information` (`UNKNOWN`) | 3,722 | 14.6% |
| `false_premise_correction` | 782 | 3.1% |
| **Total** | **25,520** | **100.0%** |

## RepLiQA-Specific Requirements Honored
- Every packed document, structured fact, and QA example preserves the extracted **article title** (`In “<title>”, answer this question: <question>`), matching the evaluator README requirement that the article title selects the relevant RepLiQA source.
- Unanswerable `repliqa_0` questions are preserved directly as `UNKNOWN` (`14.58%` of training QA).
- Raw source audit JSON: [`reports/student_ab_data_quality_audit.json`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/student_ab_data_quality_audit.json).
