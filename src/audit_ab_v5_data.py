"""Phase 4: Data quality & leakage audit for Student A and Student B V5 datasets."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-360M-Instruct"
REV = "a10cc1512eabd3dde888204e902eca88bddb4951"


def norm_q(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def audit_student(name: str, data_dir: Path, val_path: Path, tok) -> dict:
    facts = [json.loads(l) for l in (data_dir / "structured_facts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    blocks = [json.loads(l)["input_ids"] for l in (data_dir / "packed_facts/blocks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train_qa = [json.loads(l) for l in (data_dir / "teacher_qa.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_qa = [json.loads(l) for l in (data_dir / "dev_eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    val_qs = pq.read_table(val_path, columns=["question"]).to_pylist()
    val_norm = {norm_q(r["question"]) for r in val_qs}

    train_norm = {norm_q(r["question"]) for r in train_qa}
    dev_norm = {norm_q(r["question"]) for r in dev_qa}

    val_overlap_train = len(train_norm & val_norm)
    val_overlap_dev = len(dev_norm & val_norm)
    train_dev_overlap = len(train_norm & dev_norm)

    dup_q_train = len(train_qa) - len(train_norm)
    missing_src = sum(1 for r in train_qa if not r.get("source_ids"))
    empty_ans = sum(1 for r in train_qa if not (r.get("completion") or "").strip())
    unk_count = sum(1 for r in train_qa if r.get("completion") == "UNKNOWN")

    # Token length check on a sample + full max check
    lens = []
    for r in train_qa:
        txt = f"{r['prompt']} {r['completion']}"
        lens.append(len(tok.encode(txt, add_special_tokens=False)))
    max_len = max(lens) if lens else 0
    over_256 = sum(1 for l in lens if l > 256)
    mean_len = sum(lens) / max(1, len(lens))

    qtypes = dict(Counter(r["question_type"] for r in train_qa))
    res = {
        "student": name,
        "facts_count": len(facts),
        "packed_blocks": len(blocks),
        "packed_block_size": len(blocks[0]) if blocks else 0,
        "packed_tokens_per_epoch": sum(len(b) for b in blocks),
        "train_qa_total": len(train_qa),
        "unique_train_questions": len(train_norm),
        "duplicate_train_questions": dup_q_train,
        "dev_eval_total": len(dev_qa),
        "val_questions_checked": len(val_qs),
        "val_overlap_with_train": val_overlap_train,
        "val_overlap_with_dev": val_overlap_dev,
        "train_dev_overlap": train_dev_overlap,
        "missing_source_ids": missing_src,
        "empty_answers": empty_ans,
        "unknown_count": unk_count,
        "unknown_pct": round(100.0 * unk_count / max(1, len(train_qa)), 2),
        "mean_qa_tokens": round(mean_len, 1),
        "max_qa_tokens": max_len,
        "qa_over_256_tokens": over_256,
        "question_types": qtypes,
    }
    if name == "student_b":
        splits = set(f.get("source_split") for f in facts)
        res["repliqa_source_splits"] = sorted(splits)
        assert splits == {"repliqa_0"}, f"Unexpected RepLiQA split: {splits}"
    assert val_overlap_train == 0, f"Leakage detected in {name}: {val_overlap_train}"
    assert val_overlap_dev == 0, f"Dev leakage detected in {name}: {val_overlap_dev}"
    assert train_dev_overlap == 0, f"Train/dev overlap detected in {name}: {train_dev_overlap}"
    assert missing_src == 0
    assert empty_ans == 0
    return res


def main() -> None:
    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    a = audit_student("student_a", Path("data/processed/student_a"), Path(r"C:\Users\shiva\Tiny llm\participants\A\validation.parquet"), tok)
    b = audit_student("student_b", Path("data/processed/student_b"), Path(r"C:\Users\shiva\Tiny llm\participants\B\validation.parquet"), tok)
    out = {"student_a": a, "student_b": b}
    Path("reports/student_ab_data_quality_audit.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
