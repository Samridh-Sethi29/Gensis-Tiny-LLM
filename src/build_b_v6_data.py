"""Priority 2: Build improved Student B v6 QA dataset (`repliqa_0` ONLY).

Fixes the two concrete bottlenecks diagnosed in Student B v5:
1. Tightens verbose answer phrasing (strips boilerplate lead-ins and trailing periods)
   so greedy outputs match concise exact-match answers more reliably.
2. Adds missing question templates:
   - `Identify the article containing “<title>”. From that same article, <q>`
   - `In “<title>”, answer this question: <q>`
   - Reverse-recall / paraphrased recall
   - False-premise correction
   - Preserves `repliqa_0` unanswerable questions as `UNKNOWN` (~14% share).

STRICT ISOLATION: `repliqa_0` ONLY; NEVER reads answers from `participants/B/validation.parquet`.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

OFFICIAL_PROMPT = (
    "Use only learned knowledge. Answer concisely. Give all requested names separated "
    "by semicolons. Correct false claims with the recorded value. If unsure or the "
    "information is missing, reply UNKNOWN.\nQuestion: {question}\nAnswer:"
)


def norm_q(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def extract_title(doc_text: str) -> str:
    for line in doc_text.splitlines():
        line = line.strip().strip("#").strip()
        if len(line) >= 5:
            return line[:160]
    return "Untitled Article"


LEADIN_RE = re.compile(
    r"^(according to (the (article|document|text|passage|report)),?\s*|"
    r"based on (the (article|document|text|passage|report)),?\s*|"
    r"the (article|document|text|passage|report) (states|mentions|notes|says|explains|indicates) (that\s+)?|"
    r"in (the (article|document|text|passage|report)),?\s*|"
    r"yes,?\s*|no,?\s*)",
    re.I,
)


def tighten_answer(ans: str) -> str:
    s = " ".join((ans or "").strip().split())
    # Strip trailing period on short phrase answers (<= 10 words)
    s_clean = LEADIN_RE.sub("", s).strip()
    if len(s_clean) >= 2:
        s = s_clean
    if s.endswith(".") and len(s.split()) <= 12 and not re.search(r"\b(Mr|Mrs|Ms|Dr|Prof|Inc|Ltd|Co|U\.S|e\.g|i\.e)\.$", s):
        s = s[:-1].strip()
    return s


def main() -> None:
    seed = 42
    rng = random.Random(seed)
    out_dir = Path("data/processed/student_b_v6")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collision blocklist: QUESTION strings ONLY
    val_qs = pq.read_table(r"C:\Users\shiva\Tiny llm\participants\B\validation.parquet", columns=["question"]).to_pylist()
    blocked_norm = {norm_q(r["question"]) for r in val_qs}

    # STRICTLY repliqa_0 ONLY
    docs = pq.read_table("data/processed/repliqa/repliqa_0_documents.parquet").to_pylist()
    qas = pq.read_table("data/processed/repliqa/repliqa_0_qa.parquet").to_pylist()
    assert {r["source_split"] for r in docs} == {"repliqa_0"}
    assert {r["source_split"] for r in qas} == {"repliqa_0"}

    doc_title = {d["document_id"]: extract_title(d["clean_document_extracted"] or "") for d in docs}
    seen_q_norm: set[str] = set()
    collisions_avoided = 0
    rows_out: list[dict] = []

    def add_q(q: str, ans: str, qtype: str, sids: list[str]) -> bool:
        nonlocal collisions_avoided
        q = q.strip()
        ans = ans.strip()
        nq = norm_q(q)
        if not nq or not ans:
            return False
        if nq in blocked_norm:
            collisions_avoided += 1
            return False
        if nq in seen_q_norm:
            return False
        seen_q_norm.add(nq)
        rows_out.append({
            "source_ids": sids,
            "question_type": qtype,
            "question": q,
            "prompt": OFFICIAL_PROMPT.format(question=q),
            "completion": ans,
        })
        return True

    short_pool: list[str] = []
    parsed = []
    for r in qas:
        did = r["document_id"]
        t = doc_title.get(did, "Untitled Article")
        q = (r["clean_question"] or "").strip()
        is_unans = bool(r["is_unanswerable"])
        if not q:
            continue
        if is_unans:
            parsed.append((r["question_id"], did, t, q, "UNKNOWN", True))
        else:
            raw_ans = (r["clean_answer"] or "").strip()
            ans = tighten_answer(raw_ans)
            if not ans:
                continue
            parsed.append((r["question_id"], did, t, q, ans, False))
            if 3 <= len(ans) <= 40:
                short_pool.append(ans)

    for qid, did, t, q, ans, is_unans in parsed:
        sids = [qid, did]
        if is_unans:
            add_q(f"In \u201c{t}\u201d, answer this question: {q}", "UNKNOWN", "missing_information", sids)
            if rng.random() < 0.35:
                add_q(
                    f"Identify the article containing \u201c{t}\u201d. From that same article, {q}",
                    "UNKNOWN",
                    "missing_information",
                    sids,
                )
            continue

        # 1. Direct title-anchored recall (100%)
        add_q(f"In \u201c{t}\u201d, answer this question: {q}", ans, "direct_recall", sids)

        # 2. Article-identification phrasing (~45%)
        if rng.random() < 0.45:
            add_q(
                f"Identify the article containing \u201c{t}\u201d. From that same article, {q}",
                ans,
                "paraphrased_recall",
                sids,
            )

        # 3. Alternate concise phrasing (~35%)
        if rng.random() < 0.35:
            add_q(f"Based on the article \u201c{t}\u201d, {q}", ans, "paraphrased_recall", sids)

        # 4. Reverse/false-premise correction (~25% of short answers)
        if 3 <= len(ans) <= 40 and rng.random() < 0.25 and short_pool:
            wrong = rng.choice(short_pool)
            if wrong.lower() != ans.lower():
                add_q(
                    f"In \u201c{t}\u201d, a draft lists \u201c{wrong}\u201d as the answer to \u201c{q}\u201d. Give the corrected answer only.",
                    ans,
                    "false_premise_correction",
                    sids,
                )

    rng.shuffle(rows_out)
    # Keep dev_eval strictly excluded from train_rows
    dev_rows = rows_out[:250]
    train_rows = rows_out[250:]

    (out_dir / "teacher_qa.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in train_rows) + "\n",
        encoding="utf-8",
    )
    (out_dir / "dev_eval.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in dev_rows) + "\n",
        encoding="utf-8",
    )
    summary = {
        "allowed_split": "repliqa_0",
        "train_total": len(train_rows),
        "dev_total": len(dev_rows),
        "collisions_avoided": collisions_avoided,
        "by_type": dict(Counter(x["question_type"] for x in train_rows)),
        "unknown_pct": round(100.0 * sum(1 for x in train_rows if x["completion"] == "UNKNOWN") / max(1, len(train_rows)), 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
