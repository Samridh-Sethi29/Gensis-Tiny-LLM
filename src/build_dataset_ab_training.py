"""Build strictly isolated training & held-out eval sets for Student A & Student B.

Week 2 compliance:
- Student A (FictionalQA): uses canonical `fict_qa` grouped by `event_id` (90 train events /
  10 held-out eval events) so facts never leak across writing styles. Deduplicates exact
  duplicate questions within train if desired, keeping provenance IDs.
- Student B (RepLiQA): uses **`repliqa_0` ONLY** (`repliqa_0_qa.parquet`), grouped by
  `document_id` (no document shared between train and eval). Unanswerable questions are
  mapped to exact `UNKNOWN`. Eval slice is capped at 250 deterministic questions (50 docs x 5).

Usage:
    .train-venv\\Scripts\\python.exe -m src.build_dataset_ab_training
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pyarrow.parquet as pq

OFFICIAL_PROMPT = (
    "Use only learned knowledge. Answer concisely. Give all requested names separated "
    "by semicolons. Correct false claims with the recorded value. If unsure or the "
    "information is missing, reply UNKNOWN.\nQuestion: {question}\nAnswer:"
)


def build_student_a(seed: int = 42) -> dict:
    rng = random.Random(seed)
    rows = pq.read_table("data/processed/fictionalqa/fict_qa.parquet").to_pylist()
    events = sorted({r["event_id"] for r in rows})
    rng.shuffle(events)
    eval_events = set(events[:10])
    train_events = set(events[10:])

    out_dir = Path("data/training/dataset_a")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_items = []
    eval_items = []
    seen_eval_q = set()

    for r in rows:
        q = (r["clean_question"] or "").strip()
        ans = (r["clean_natural_answer"] or r["clean_span_answer"] or "").strip()
        if not q or not ans:
            continue
        item = {
            "question_id": r["question_id"],
            "event_id": r["event_id"],
            "fiction_id": r["fiction_id"],
            "source_ids": [r["fiction_id"], r["event_id"]],
            "question": q,
            "prompt": OFFICIAL_PROMPT.format(question=q),
            "completion": ans,
            "expected_answer": ans,
        }
        if r["event_id"] in eval_events:
            # Keep unique root questions for clean eval (avoid style-dup inflation)
            if r.get("duplicate_relationship") is None and q.lower() not in seen_eval_q:
                seen_eval_q.add(q.lower())
                eval_items.append(item)
        else:
            train_items.append(item)

    (out_dir / "sft_train.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in train_items) + "\n",
        encoding="utf-8",
    )
    (out_dir / "eval_heldout_events.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in eval_items) + "\n",
        encoding="utf-8",
    )
    return {
        "train_events": len(train_events),
        "eval_events": len(eval_events),
        "train_rows": len(train_items),
        "eval_rows": len(eval_items),
    }


def build_student_b(seed: int = 42, eval_docs_count: int = 50) -> dict:
    rng = random.Random(seed)
    rows = pq.read_table("data/processed/repliqa/repliqa_0_qa.parquet").to_pylist()
    splits = {r["source_split"] for r in rows}
    assert splits == {"repliqa_0"}, f"Forbidden splits found: {splits}"

    doc_ids = sorted({r["document_id"] for r in rows})
    rng.shuffle(doc_ids)
    eval_docs = set(doc_ids[:eval_docs_count])

    out_dir = Path("data/training/dataset_b")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_items = []
    eval_items = []
    unans_train = 0
    unans_eval = 0

    for r in rows:
        q = (r["clean_question"] or "").strip()
        is_unans = bool(r["is_unanswerable"])
        ans = "UNKNOWN" if is_unans else (r["clean_answer"] or "").strip()
        if not q or not ans:
            continue
        item = {
            "question_id": r["question_id"],
            "document_id": r["document_id"],
            "source_split": r["source_split"],
            "source_ids": [r["document_id"]],
            "is_unanswerable": is_unans,
            "question": q,
            "prompt": OFFICIAL_PROMPT.format(question=q),
            "completion": ans,
            "expected_answer": ans,
        }
        if r["document_id"] in eval_docs:
            eval_items.append(item)
            if is_unans:
                unans_eval += 1
        else:
            train_items.append(item)
            if is_unans:
                unans_train += 1

    (out_dir / "sft_train_repliqa0.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in train_items) + "\n",
        encoding="utf-8",
    )
    (out_dir / "eval_heldout_repliqa0.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in eval_items) + "\n",
        encoding="utf-8",
    )
    return {
        "allowed_split": "repliqa_0",
        "train_docs": len(doc_ids) - len(eval_docs),
        "eval_docs": len(eval_docs),
        "train_rows": len(train_items),
        "train_unanswerable": unans_train,
        "eval_rows": len(eval_items),
        "eval_unanswerable": unans_eval,
    }


if __name__ == "__main__":
    summary = {
        "student_a_fictionalqa": build_student_a(),
        "student_b_repliqa_0": build_student_b(),
    }
    Path("reports/dataset_ab_training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
