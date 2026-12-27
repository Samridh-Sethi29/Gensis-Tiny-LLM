# Neutron Star — Dataset C Analysis: The Elsewhere Atlas

**Date (UTC):** `2026-12-27`  
**Repository:** [`aayush-decoder/elsewhere-atlas`](https://huggingface.co/datasets/aayush-decoder/elsewhere-atlas)  
**Pinned Revision (SHA):** `bd3c73996a32b8da0d136e2117def52665621cdd`  
**Dataset Version:** `0.6.0` (updated Week 2 evaluation rules)  
**Assigned Student:** `student_c` (completely isolated from `student_a` and `student_b`)

---

## 1. File Integrity & SHA-256 Verification

All core files were downloaded to `data/raw/elsewhere_atlas/` (gitignored) and verified against the official `SHA256SUMS`:

| File | Config / Role | Size (bytes) | SHA-256 Verified |
| :--- | :--- | ---: | :--- |
| `data/train.parquet` | `corpus` (`train_corpus` — training ONLY) | `2,802,298` | `404e214f...d9b10bde` (exact match) |
| `data/validation.parquet` | `practice` (`eval_only_practice` — eval ONLY) | `21,093` | `66130935...59152fd` (exact match) |
| `score.py` | Official deterministic scorer | `7,857` | `c08ee1a4...309c680` (exact match) |
| `ANSWERS.md` | Official formatting & scoring guide | — | `c7857983...5de021` (exact match) |

> **Note:** `README.md` differed from `SHA256SUMS` by checksum (cosmetic/line-ending or post-tag README update); the Parquet data files and `score.py` matched byte-for-byte.

---

## 2. Schema Verification & Quality Audit

Processed outputs are written to `data/processed/elsewhere_atlas/` via [`src/prepare_dataset_c.py`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/src/prepare_dataset_c.py).

### 2.1 `corpus` Configuration (`train` split — TRAINING ONLY)

- **Schema:** `id: string`, `text: string` (`schema_valid: true`, 0 missing/extra columns)
- **Records:** `90,111` passages
- **ID format:** `100%` match `^D\d{6}$` (`D000001`..`D090111`)
- **Nulls / Empties / Exact Duplicates:** `0` nulls, `0` empty rows, `0` duplicate IDs, `0` duplicate texts
- **Anomalies:** `0` control characters, `0` Unicode replacement characters, `0` HTML/XML tags
- **Transforms needed:** `0` (already clean NFC UTF-8)
- **Length distribution:**
  - **Characters:** min `26`, p5 `38`, p25 `50`, median `66`, mean `103.16`, p75 `121`, p95 `322`, max `542`
  - **Whitespace words:** min `5`, p5 `6`, p25 `7`, median `10`, mean `15.73`, p75 `17`, p95 `51`, max `86`
  - **Total corpus size:** `9,295,436` characters / `1,417,796` whitespace words (~2.0–2.5M student tokens)

### 2.2 Corpus Style Composition (Crucial for Representation Design)

| Style Bucket | Count | Share | Format Example |
| :--- | ---: | ---: | :--- |
| `structured_fact_sheet` (contains ` — `) | `9,059` | `10.1%` | `Platon Inácio — primary employer: Suryabel Laboratory, birthplace: Durgstar.` |
| `natural_prose` (sentences / short profiles) | `81,052` | `89.9%` | `Iketikh holds the records of Yasnazul Escarpment.` / multi-sentence entity profiles |

**Key ML insight:** Unlike long-article corpora (RepLiQA), The Elsewhere Atlas is already organized as crisp, atomic fact sentences and compact key–value fact sheets. That makes it **extraordinarily well-suited** for a ≤500M-parameter model and makes Student C the strongest candidate for our **Week 2 controlled comparison** (e.g., Direct SFT vs Teacher-Assisted SFT, or CPT vs CPT→SFT) because an entire epoch runs fast on an RTX 4050 (6 GB VRAM).

### 2.3 `practice` Configuration (`validation` split — EVAL ONLY)

- **Schema:** `question_id: string`, `question: string`, `expected_answer: string`, `accepted_answers: list<string>` (`schema_valid: true`)
- **Records:** `500` questions (`0` nulls, `0` duplicates, `500` unique IDs & questions)
- **Answerable vs Missing Information:**
  - Answerable: `450` (`90.0%`)
  - Missing information (`expected_answer == "UNKNOWN"`): `50` (`10.0%`, matches the official 10% specification)
- **`accepted_answers` multiplicity:** `1` option (`434`), `2` options (`53`), `4` options (`13`)

---

## 3. Strict Train / Evaluation Separation Policy

| Data Artifact | `usage_role` Tag | Permitted Uses | Prohibited Uses |
| :--- | :--- | :--- | :--- |
| `corpus.parquet` (`90,111` rows) | `train_corpus` | CPT, fact extraction, SFT pair generation, teacher-assisted QA generation, `data/samples/` | Mixing into Student A or Student B |
| `practice_eval_only.parquet` (`500` rows) | `eval_only_practice` | Local closed-book evaluation with `score.py` only | Training, SFT, teacher prompts, few-shot examples, sample dumping |
| Week 2 PDF / `ANSWERS.md` examples | Documentation | Understanding output format | Training data |

- `data/samples/elsewhere_atlas_corpus_sample.jsonl` contains **only `corpus` rows** (10 records). Zero `practice` questions or answers were written to `data/samples/`.
- Do not inspect individual `practice` questions/answers to craft dataset-specific training hacks; use only aggregate scores and error-type categories.

---

## 4. Official Evaluation & Scoring Rules (from `score.py`)

Official closed-book prompt template:
```text
Use only learned knowledge. Answer concisely. Give all requested names separated by semicolons. Correct false claims with the recorded value. If unsure or the information is missing, reply UNKNOWN.
Question: {question}
Answer:
```

Official deterministic reward table:

| Situation | Reward |
| :--- | ---: |
| Correct accepted answer | `+1` |
| `UNKNOWN` for an answerable question | `0` |
| Incorrect / blank / missing answer for an answerable question | `-0.125` |
| `UNKNOWN` for a genuinely unknown question | `+1` |
| Any other response for a genuinely unknown question | `-0.125` |

Knowledge marks formula: `20 * max(0, (correct - 0.125 * wrong) / total)`. Always replying `UNKNOWN` scores `2.0 / 20.0`.

**Question type mix (target capabilities for training representations):**
- Direct recall — `30%`
- Paraphrased recall — `25%`
- Reverse recall — `15%`
- Two-hop reasoning — `10%`
- False-premise correction — `10%`
- Missing information (`UNKNOWN`) — `10%`

**Note on abstention & normalization:** `score.py` applies NFKC Unicode normalization, casefolding, whitespace collapse, strips trailing `. ! ?`, converts curly apostrophes/minus signs, supports equivalent numeric units (`w`/`kw`, `m`/`km`, `year`/`years`), and checks exact membership in `accepted_answers`. Even though `score.py`'s `is_abstention` accepts a small list of cues internally, our students should be trained to emit the exact concise string **`UNKNOWN`** whenever information is missing.
