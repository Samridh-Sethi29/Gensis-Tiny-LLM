# Research Plan — Next Experiment (Week 1 / Step 6)

> Complete this after running the Week 1 Step 5 pilot SFT experiment.

## 1. Observations From Week 1 Pilot
- Corpus / subset used: _TBD (or PENDING official release)_
- Model & approved revision: _TBD_
- Student tokens spent: _TBD_
- Base vs. SFT accuracy (preliminary checker):
  - Recall: _base → SFT_
  - Reasoning: _base → SFT_
  - False-premise correction: _base → SFT_
  - UNKNOWN: _base → SFT_
- Representative failure examples (2–5): _TBD_

## 2. Hypothesis to Test Next
- _State a clear, falsifiable hypothesis (e.g., paraphrase diversity vs. raw text repetition, QA format vs. CPT, LoRA rank, or model size under fixed token budget)._

## 3. Baseline to Compare Against
- _Specify exact checkpoint, eval file, decoding settings (`do_sample=false`), and metric._

## 4. How We Keep the Comparison Fair
- Identical held-out practice questions and prompt template.
- Identical decoding settings and checker version.
- Matched non-padding student token budget across runs (logged in `logs/resource_log.csv`).
- Strictly isolated per dataset (no cross-student weight/adapter/example sharing).
- All failed trials logged.
