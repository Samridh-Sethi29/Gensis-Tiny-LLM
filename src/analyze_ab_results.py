"""Analyze Student A and B validation results by answerable vs UNKNOWN and rough question type."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq


def classify_q(q: str, expected: str) -> str:
    ql = q.lower()
    if expected.strip().upper() == "UNKNOWN":
        return "missing_information"
    if "using x for that answer" in ql or "first resolve this clue" in ql:
        return "two_hop_reasoning"
    if any(p in ql for p in ["correct value", "replace it", "someone wrote", "false", "a draft lists", "claimed", "incorrect", "actually"]):
        return "false_premise_correction"
    if "which calendar year" in ql or "in the fact list" in ql:
        return "fact_list_year"
    if any(p in ql for p in ["which article", "which event", "which fictional", "which report"]):
        return "reverse_recall"
    return "direct_or_paraphrase"


def analyze(label: str, val_path: Path, pred_path: Path, score_path: Path) -> dict:
    val_rows = {r["question_id"]: r for r in pq.read_table(val_path).to_pylist()}
    preds = {}
    for line in pred_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            preds[obj["question_id"]] = obj["prediction"]
    score = json.loads(score_path.read_text(encoding="utf-8"))
    details = {d["question_id"]: d for d in score["details"]}

    emitted_unk = sum(1 for v in preds.values() if v.strip().upper() == "UNKNOWN")
    empty_preds = sum(1 for v in preds.values() if not v.strip())

    ans_total = ans_corr = ans_abst = ans_wrong = 0
    unk_total = unk_corr = unk_wrong = 0
    by_cat = defaultdict(lambda: {"total": 0, "correct": 0, "abstained": 0, "wrong": 0})
    wrong_samples = []

    for qid, r in val_rows.items():
        exp = (r["expected_answer"] or "").strip()
        is_unk = exp.upper() == "UNKNOWN"
        out = details[qid]["outcome"]
        pred = preds.get(qid, "")
        cat = classify_q(r["question"], exp)

        by_cat[cat]["total"] += 1
        by_cat[cat][out] += 1

        if is_unk:
            unk_total += 1
            if out == "correct":
                unk_corr += 1
            else:
                unk_wrong += 1
        else:
            ans_total += 1
            if out == "correct":
                ans_corr += 1
            elif out == "abstained":
                ans_abst += 1
            else:
                ans_wrong += 1

        if out == "wrong" and len(wrong_samples) < 8:
            wrong_samples.append({
                "qid": qid,
                "cat": cat,
                "q": r["question"][:160],
                "expected": exp[:80],
                "pred": pred[:80],
            })

    return {
        "label": label,
        "n": len(val_rows),
        "knowledge_marks": score["knowledge_marks"],
        "accuracy_pct": round(100.0 * score["accuracy"], 2),
        "counts": score["counts"],
        "emitted_unknown": emitted_unk,
        "empty_predictions": empty_preds,
        "answerable": {"total": ans_total, "correct": ans_corr, "abstained": ans_abst, "wrong": ans_wrong},
        "unknown": {"total": unk_total, "correct": unk_corr, "wrong": unk_wrong},
        "by_category": dict(by_cat),
        "sample_wrongs": wrong_samples,
    }


def main() -> None:
    a = analyze(
        "Student A (stage2_ep2)",
        Path(r"C:\Users\shiva\Tiny llm\participants\A\validation.parquet"),
        Path("results/student_a_v5/stage2_ep2_preds.jsonl"),
        Path("results/student_a_v5/stage2_ep2_score.json"),
    )
    b = analyze(
        "Student B (stage2_ep2)",
        Path(r"C:\Users\shiva\Tiny llm\participants\B\validation.parquet"),
        Path("results/student_b_v5/stage2_ep2_preds.jsonl"),
        Path("results/student_b_v5/stage2_ep2_score.json"),
    )
    out = {"student_a": a, "student_b": b}
    Path("reports/student_ab_category_diagnostics.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
