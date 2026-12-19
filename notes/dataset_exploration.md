# Dataset Exploration Notes (Week 1 / Step 2)

> **Rule:** Use **only the official organizer release** for each dataset. Do **not** download public copies of FictionalQA or RepLiQA to train on. Mark unreleased datasets as `PENDING`.

## Status Overview

| Dataset | Name | Official Release Status | Format | Sample Count | Token Count (Tokenizer) | Notes |
|---|---|---|---|---|---|---|
| A | FictionalQA | PENDING | _TBD_ | _TBD_ | _TBD_ | Fictional events in different styles; inspect repeated facts & paraphrases |
| B | RepLiQA | PENDING | _TBD_ | _TBD_ | _TBD_ | Longer fictional documents; inspect doc length, references, fact density |
| C | Genesis Knowledge Corpus | PENDING | _TBD_ | _TBD_ | _TBD_ | Connected fictional world; explore records & relationships without assuming hidden eval structure |

## Per-Dataset Notes

### Dataset A — FictionalQA
- Status: `PENDING official organizer release`
- Once released, run:
  ```powershell
  python scripts/explore_dataset.py --input data/dataset_a/<file> --tokenizer <approved-model> --out notes/eda_dataset_a.json
  ```
- Record: format, sample count, token counts, length distribution, duplicates/repeated facts, hard question examples, training representation ideas, source ID preservation.

### Dataset B — RepLiQA
- Status: `PENDING official organizer release`
- Once released, run `scripts/explore_dataset.py` on `data/dataset_b/<file>`.

### Dataset C — Genesis Knowledge Corpus
- Status: `PENDING official organizer release`
- Full specifications remain private until organizers release the relevant material.
