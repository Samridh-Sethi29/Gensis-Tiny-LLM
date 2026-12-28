"""Summarize closed-book predictions JSONL + official score JSON."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq


def main(score_path: str, preds_path: str, val_path: str = "data/raw/elsewhere_atlas/data/validation.parquet") -> None:
    score = json.loads(Path(score_path).read_text(encoding="utf-8"))
    preds = [json.loads(line) for line in Path(preds_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    q_rows = {r["question_id"]: r for r in pq.read_table(val_path).to_pylist()}

    print("=== META ===")
    print(json.dumps(score.get("meta", {}), indent=2))
    print(
        f"n={score['n']} | accuracy={score['accuracy']*100:.2f}% | "
        f"outcomes={score['outcomes']} | raw={score['raw']:.4f} | "
        f"knowledge_marks={score['knowledge_marks']:.2f}/20"
    )

    empty_cnt = sum(1 for p in preds if not p["prediction"].strip())
    unk_pred = sum(1 for p in preds if p["prediction"].strip().upper() == "UNKNOWN")
    verbose_abst = sum(
        1
        for p in preds
        if any(
            kw in p["prediction"].lower()
            for kw in ["do not know", "don't know", "cannot", "not have", "unable", "sorry", "no information", "unknown"]
        )
    )
    print(f"empty={empty_cnt} | exact_UNKNOWN={unk_pred} | verbose_abstention_like={verbose_abst}")

    details = {d["question_id"]: d for d in score.get("details", [])}
    if details:
        ans_c = sum(1 for k, q in q_rows.items() if q["expected_answer"] != "UNKNOWN" and details[k]["outcome"] == "correct")
        ans_a = sum(1 for k, q in q_rows.items() if q["expected_answer"] != "UNKNOWN" and details[k]["outcome"] == "abstained")
        ans_w = sum(1 for k, q in q_rows.items() if q["expected_answer"] != "UNKNOWN" and details[k]["outcome"] == "wrong")
        unk_c = sum(1 for k, q in q_rows.items() if q["expected_answer"] == "UNKNOWN" and details[k]["outcome"] == "correct")
        unk_w = sum(1 for k, q in q_rows.items() if q["expected_answer"] == "UNKNOWN" and details[k]["outcome"] == "wrong")
        print(f"ANSWERABLE (450): correct={ans_c}, abstained_UNKNOWN={ans_a}, wrong={ans_w}")
        print(f"UNANSWERABLE (50): correct_UNKNOWN={unk_c}, wrong={unk_w}")

        print("\n=== SAMPLE CORRECT ANSWERABLE (up to 10) ===")
        shown = 0
        for p in preds:
            q = q_rows[p["question_id"]]
            if q["expected_answer"] != "UNKNOWN" and details[p["question_id"]]["outcome"] == "correct":
                print(f"[OK] {p['question_id']} | Q: {q['question']} | exp: {q['expected_answer']!r} | pred: {p['prediction']!r}")
                shown += 1
                if shown >= 10:
                    break

    print("\n=== SAMPLE FAILURES (3 UNKNOWN-expected + 5 answerable) ===")
    shown_unk = 0
    shown_ans = 0
    for p in preds:
        q = q_rows[p["question_id"]]
        if q["expected_answer"] == "UNKNOWN" and shown_unk < 3:
            print(f"[UNK] {p['question_id']} | Q: {q['question']} | exp: {q['expected_answer']} | pred: {p['prediction'][:140]!r}")
            shown_unk += 1
        elif q["expected_answer"] != "UNKNOWN" and shown_ans < 5:
            print(f"[ANS] {p['question_id']} | Q: {q['question']} | exp: {q['expected_answer']} | pred: {p['prediction'][:140]!r}")
            shown_ans += 1
        if shown_unk >= 3 and shown_ans >= 5:
            break


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
