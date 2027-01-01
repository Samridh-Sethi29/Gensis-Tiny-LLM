"""Verify v3 overnight dataset integrity, zero duplicates, zero leakage, and print pilot samples."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pyarrow.parquet as pq


def nq(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def main() -> None:
    base = Path("data/processed/student_c_overnight")
    pilot = [json.loads(l) for l in (base / "pilot_verified_qa.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train = [json.loads(l) for l in (base / "teacher_qa.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dev = [json.loads(l) for l in (base / "dev_eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    prac = pq.read_table("data/processed/elsewhere_atlas/practice_eval_only.parquet", columns=["question"]).to_pylist()

    p_set = {nq(r["question"]) for r in prac}
    d_set = {nq(r["question"]) for r in dev}
    t_set = {nq(r["question"]) for r in train}

    print(f"train_rows={len(train)} | unique_norm_q={len(t_set)} | dups={len(train)-len(t_set)}")
    print(f"train vs practice norm overlap={len(t_set & p_set)}")
    print(f"train vs dev norm overlap     ={len(t_set & d_set)}")
    assert len(train) == len(t_set), "Duplicates found!"
    assert len(t_set & p_set) == 0, "Practice leakage found!"
    assert len(t_set & d_set) == 0, "Dev leakage found!"

    print("\n=== PILOT SAMPLES (2 per question type) ===")
    seen: dict[str, int] = {}
    for r in pilot:
        qt = r["question_type"]
        if seen.get(qt, 0) < 2:
            seen[qt] = seen.get(qt, 0) + 1
            print(f"  [{qt}] Q: {r['question']} -> A: {r['completion']!r} (src={r['source_ids']})")
    print("ALL v3 VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
