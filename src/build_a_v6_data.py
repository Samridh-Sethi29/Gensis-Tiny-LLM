"""Priority 3: Build Student A v6 QA dataset adding reverse-recall `X` templates.

Preserves all verified `data/processed/student_a/teacher_qa.jsonl` rows and adds
deterministic reverse-recall `X` clue questions derived strictly from
`data/processed/fictionalqa/{fict_qa,seeds}.parquet` to directly target Student A's
#1 remaining error mode without modifying `models/student_a/final_best/`.

STRICT ISOLATION: NEVER reads answers from `participants/A/validation.parquet`.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

OFFICIAL_PROMPT = (
    "Use only learned knowledge. Answer concisely. Give all requested names separated "
    "by semicolons. Correct false claims with the recorded value. If unsure or the "
    "information is missing, reply UNKNOWN.\nQuestion: {question}\nAnswer:"
)

STOP_NAMES = {"the", "a", "an", "in", "on", "of", "for", "to", "and", "or", "at", "by", "from", "what", "who", "when", "where", "how", "why", "which", "did", "was", "were", "is", "are", "does", "do"}
CAP_PHRASE_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,4})\b")


def norm_q(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def main() -> None:
    rng = random.Random(42)
    out_dir = Path("data/processed/student_a_v6")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collision blocklist: QUESTION strings ONLY
    val_qs = pq.read_table(r"C:\Users\shiva\Tiny llm\participants\A\validation.parquet", columns=["question"]).to_pylist()
    blocked_norm = {norm_q(r["question"]) for r in val_qs}

    base_rows = [
        json.loads(l)
        for l in Path("data/processed/student_a/teacher_qa.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    seen_q_norm = {norm_q(r["question"]) for r in base_rows}
    out_rows = list(base_rows)

    fict_qa = pq.read_table("data/processed/fictionalqa/fict_qa.parquet").to_pylist()
    rev_added = 0
    collisions_avoided = 0

    for r in fict_qa:
        q = (r["clean_question"] or "").strip()
        ans = (r["clean_natural_answer"] or r["clean_span_answer"] or "").strip()
        if not q or not ans or len(ans) > 60:
            continue
        # Find proper-noun entity spans inside the question (not the question start word)
        cands = []
        for m in CAP_PHRASE_RE.finditer(q):
            span = m.group(1).strip()
            if m.start() == 0 and span.split()[0].lower() in STOP_NAMES:
                continue
            if span.lower() == ans.lower():
                continue
            if len(span) >= 5 and span.lower() not in STOP_NAMES:
                cands.append(span)
        if not cands:
            continue
        target_name = cands[0]
        q_masked = q.replace(target_name, "X", 1)
        if q_masked == q:
            continue
        q_rev = f"The answer to \u201c{q_masked}\u201d is \u201c{ans}\u201d. What name does X stand for?"
        nq = norm_q(q_rev)
        if nq in blocked_norm:
            collisions_avoided += 1
            continue
        if nq not in seen_q_norm:
            seen_q_norm.add(nq)
            out_rows.append({
                "source_ids": [r["question_id"], r["event_id"]],
                "question_type": "reverse_recall",
                "question": q_rev,
                "prompt": OFFICIAL_PROMPT.format(question=q_rev),
                "completion": target_name,
            })
            rev_added += 1

    rng.shuffle(out_rows)
    (out_dir / "teacher_qa.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in out_rows) + "\n",
        encoding="utf-8",
    )
    summary = {
        "base_rows": len(base_rows),
        "reverse_recall_x_added": rev_added,
        "total_rows": len(out_rows),
        "collisions_avoided": collisions_avoided,
        "by_type": dict(Counter(x["question_type"] for x in out_rows)),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
