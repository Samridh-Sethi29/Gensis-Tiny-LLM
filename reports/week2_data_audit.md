# Neutron Star — Week 2 Data Quality, Leakage & Provenance Audit (v2)

**Date (UTC):** `2026-12-27`  
**Audit Script:** [`src/audit_week2_data.py`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/src/audit_week2_data.py)  
**Machine-Readable Audit:** [`reports/week2_data_audit.json`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/week2_data_audit.json)  
**UNKNOWN Rejection Report:** [`reports/unknown_audit_report.json`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/reports/unknown_audit_report.json)  
**Model Weights Downloaded / Training Started:** **`NO`**

---

## 1. Executive Summary (v2 — All 6 Question Types)

| Audit Check | Result | Status |
| :--- | :--- | :--- |
| **Dataset C SFT total rows** | **`63,902`** (`direct`: 26,973, `paraphrased`: 13,487, `two_hop`: 6,000, `false_premise`: 6,000, `UNKNOWN`: 5,725, `reverse`: 5,717) | **PASS** |
| **Exact / normalized duplicate questions** | `0` exact, `0` normalized (`63,902` unique) | **PASS** |
| **Conflicting answers** | `0` | **PASS** |
| **Answer formatting issues** | `0` (all single-line, concise, trimmed; `UNKNOWN` exact) | **PASS** |
| **Source ID provenance** | `0` missing or invalid `source_ids` | **PASS** |
| **Answerable grounding** | `0` unsupported answerable rows | **PASS** |
| **Two-hop verification (`6,000` rows)** | `0` invalid hops (both hops grounded in cited `source_ids`) | **PASS** |
| **False-premise verification (`6,000` rows)** | `0` invalid (`false_val != true_val`, `true_val == completion`, grounded) | **PASS** |
| **Strict typed `UNKNOWN` audit (`5,725` rows)** | `0` incompatible entity types, `0` same-subject prose hits, `0` bad formats (`269` rejected candidates logged) | **PASS** |
| **Practice question leakage (`500` Qs)** | **`0` exact overlap, `0` normalized overlap, `0` CPT ID overlap** (`11` wording collisions rephrased; zero answers read) | **PASS** |
| **Dataset A (FictionalQA)** | `seeds`: 100, `fictsheets`: 100, `fictions`: 1,500, `fict_qa`: 7,500 (rev `131cb74f...`) | **PASS** |
| **Dataset B (`repliqa_0` ONLY)** | `3,591` unique docs, `17,955` QA rows; `0` forbidden `repliqa_1..4` files | **PASS** |

---

## 2. How the v1 Audit Flaws Were Resolved

1. **`UNKNOWN` generation fixed (Task 1):**
   - Recovered the **exact 12-type ontology** from structured sheets (`person`, `city`, `organization`, `instrument`, `book`, `landmark`, `expedition`, `region`, `dish`, `festival`, `tradition`, `country`), classifying **`2,997 / 2,997` (`100%`)** of structured entities (`0` untyped).
   - Restricted candidate missing attributes strictly to the entity's own type schema (eliminating impossible questions like `team size` of a city).
   - Checked **every** structured sheet AND **subject-aligned prose sentences** across all `90,111` corpus passages — **`5,994`** candidates evaluated → **`5,725`** accepted, **`269`** rejected (`rejected_prose_same_subject_cue`) and logged in `reports/unknown_audit_report.json`.
2. **Two-hop reasoning added (Task 2):** `6,000` deterministic `Sheet1(ent1, link_attr, ent2)` → `Sheet2(ent2, target_attr, val)` joins with both `source_ids` and `intermediate_entity` preserved.
3. **False-premise correction added (Task 3):** `6,000` examples replacing a verified fact's value with a demonstrably different same-attribute value, returning the exact `true_value` directly (never yes/no).
4. **Practice collisions resolved (Task 4):** Used **only** normalized `question` strings (never answers) as a collision-avoidance blocklist so template paraphrasing avoided all overlaps while keeping every supporting fact in training (`11` rephrased, final overlap: **`0` exact / `0` normalized**).

---

## 3. Remaining Limitations (Transparent Notes)

- **Prose-only entities:** Entities appearing *only* in the `81,052` natural-prose passages (without a structured ` — ` sheet) are covered by CPT (`cpt_corpus.jsonl`), not yet by the deterministic QA extractor.
- **No entity alias table:** The Elsewhere Atlas corpus uses canonical entity names; implicit pronouns across separate documents are not yet resolved by the heuristic checker.
- **Gates still active before training:** Confirm organizer approval for `HuggingFaceTB/SmolLM2-360M-Instruct` (`a10cc1512eabd3dde888204e902eca88bddb4951`) and verify `>= 3.0 GiB` free system RAM before downloading model weights.
