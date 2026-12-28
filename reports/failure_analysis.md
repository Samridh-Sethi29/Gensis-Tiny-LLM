# Neutron Star — Failure Analysis Report (Week 2)

**Date (UTC):** `2026-12-28`

---

## 1. Taxonomy of Observed Failure Modes (Dataset C — 500 Official Practice Questions)

| Failure Mode | Untouched Baseline | CPT-Only | Exp A (Direct SFT) | Exp B (CPT → SFT) |
| :--- | :--- | :--- | :--- | :--- |
| **Verbose full-sentence output** | `~100%` (breaks exact match) | High | **`0%`** (concise single value) | **`0%`** (concise single value) |
| **Verbose abstention (`"I don't know"`)** | `2` | `0` | **`0`** (`65` exact `UNKNOWN`) | **`0`** (`26` exact `UNKNOWN`) |
| **Right type, wrong entity binding** | N/A | Common | **Primary bottleneck** (`pandeiro` vs `bayan`, `coral` vs `jade`, `December` vs `June`) | **Reduced** (`27` vs `23` correct answerables!) |
| **Hallucination on `UNKNOWN` Qs (`50`)** | `50 / 50` (`100%`) | `50 / 50` | `31 / 50` (`62%`) | **`42 / 50` (`84%` — overconfidence regression after CPT!)** |
| **False abstention on answerable Qs (`450`)** | `0 / 450` | `0 / 450` | `46 / 450` (`10.2%`) | `18 / 450` (`4.0%`) |

---

## 2. Representative Side-by-Side Cases (Baseline vs Exp A vs Exp B)

| ID | Question (abridged) | Expected | Baseline | Exp A (Direct SFT) | Exp B (CPT → SFT) | Lesson |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `validation-0001` | Riokita Balalaika Samba Festival opening instrument (false premise: sitar) | `bayan` | full sentence | `pandeiro` | **`bayan` ✓** | CPT fixed entity binding! |
| `validation-0002` | Currency of Sakazim | `Sawacedro yen` | `Japanese yen (JPY)` | `Kshetravesn yen` | `Kshetraipê rouble` | Cross-entity confusion (rare proper noun) |
| `validation-0004` | Musical instrument Décio Godoy prefers | `UNKNOWN` | `guitar` | `taiko` | `bansuri` | Hard `UNKNOWN` — model guesses plausible instrument |
| `validation-0005` | When Lavanya Nigam joined primary employer | `UNKNOWN` | `2020` | **`UNKNOWN` ✓** | `2018` | CPT made model overconfident |
| `validation-0006` | Catalogue cover colour for Pratasurya Expedition | `jade` | full sentence | `coral` | `UNKNOWN` | Safe abstention (`0`) beats wrong guess (`-0.125`) |
| `validation-0015` | When Solsora Foundation last won a prize | `UNKNOWN` | `2023` | **`UNKNOWN` ✓** | `2026` | CPT dropped `UNKNOWN` recall |
| `validation-0050` | Weekly market day of Wilson Kashiwagi's birthplace (2-hop) | `Wednesday` | full sentence | wrong | **`Wednesday` ✓** | CPT improved 2-hop entity linkage! |
| `validation-0159` | Kundmori Receiver catalogue entry year (false premise: 2035) | `2033` | full sentence | **`2033` ✓** | wrong | Both methods learn false-premise syntax |

---

## 3. Priority Improvements for Week 3

1. **Multi-epoch CPT + Higher `UNKNOWN` Calibration:** CPT clearly boosts factual memory (`23` → `27`, loss `1.24` → `1.00`) — running 2–3 CPT epochs and increasing `UNKNOWN` weighting/share during SFT should capture **both** high recall and strong abstention (`≥ 38%`).
2. **Prose-Entity QA Extraction:** Currently `sft_verified_qa.jsonl` extracts deterministic QAs from the `9,059` structured sheets; adding parser/teacher QAs for the `81,052` prose passages will cover the remaining missing entity-fact bindings.
3. **Strict ChatML Evaluation Across All 3 Students:** Update `eval_closed_book.py` (or use `eval_official.py --use-chat-template`) for Students A and B.
