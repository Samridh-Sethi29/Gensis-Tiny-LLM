# Neutron Star — Dataset C Training Representation & Quality Report

**Generated (UTC):** `2026-12-27`  
**Source:** `data/processed/elsewhere_atlas/corpus.parquet` (`usage_role='train_corpus'`, `90,111` passages)  
**Practice/Eval data touched:** **`NO` (0 practice questions or answers read)**  
**Seed:** `42`

---

## 1. Two-Stage Training Representations (for Experiment A vs Experiment B)

| Artifact | Format | Rows | Used In | Provenance |
| :--- | :--- | ---: | :--- | :--- |
| `data/training/dataset_c/cpt_corpus.jsonl` | Raw corpus passages (`text`) | `90,111` | Experiment B (CPT stage only) | All `D000001`..`D090111` |
| `data/training/dataset_c/sft_verified_qa.jsonl` | Official `PROMPT` → concise value / `UNKNOWN` | `51,476` | **Identical** for Exp A & Exp B SFT | Verified from `9,059` structured fact sheets |

---

## 2. SFT Example Breakdown by Question Type

| Question Type | Count | Share | Verification Rule |
| :--- | ---: | ---: | :--- |
| `direct_recall` | `26,973` | `52.4%` | Exact `(entity, attr, val)` tuple from structured fact sheet |
| `missing_information` | `5,148` | `10.0%` | Common world attribute absent from entity record -> exact `UNKNOWN` |
| `paraphrased_recall` | `13,638` | `26.5%` | Alternate phrasing of verified `(entity, attr, val)` fact |
| `reverse_recall` | `5,717` | `11.1%` | Unique `(attr, val) -> entity` mapping verified in structured index |

---

## 3. Why Start With Deterministic Fact-Sheet Extraction?

- **Zero hallucination risk:** Every single answer comes verbatim from an official corpus passage ID (`D######`). No outside knowledge or teacher guesses.
- **Exact output format alignment:** Trains the student to emit ONLY the concise value (never full sentences or explanations) and exact `UNKNOWN` for missing attributes.
- **Clean controlled comparison:** Both Experiment A (`Direct SFT`) and Experiment B (`CPT -> SFT`) train their SFT stage on this **exact same** `sft_verified_qa.jsonl` file.
- **Known limitation (next iteration):** `two_hop_reasoning` and `false_premise_correction` are not yet synthesized from the deterministic parser; they can be added in a follow-up teacher-assisted or graph-join pass once the controlled comparison baseline is established.

---

## 4. Top 10 Extracted Attributes

| Attribute | Occurrences |
| :--- | ---: |
| `archive city` | `1,155` |
| `latest review year` | `771` |
| `primary employer` | `699` |
| `birthplace` | `699` |
| `birth year` | `699` |
| `profession` | `699` |
| `favourite pastime` | `699` |
| `first language` | `699` |
| `current city of residence` | `699` |
| `latest prize year` | `541` |
