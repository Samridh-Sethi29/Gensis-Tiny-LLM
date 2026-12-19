"""Reusable closed-book evaluation script for Genesis 2.0 Week 1 Step 4.

STRICT CLOSED-BOOK RULE:
Only the `question` field is ever sent to the model. Source documents, context,
and expected answers are NEVER included in the prompt.

NOTE: Scoring below uses a simple normalized exact/substring match and MUST be
labeled PRELIMINARY until replaced by the official organizer checker.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import string
import time
from collections import defaultdict
from pathlib import Path


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text)
    return text


def preliminary_check(expected: str, prediction: str) -> bool:
    """PRELIMINARY heuristic checker — replace with official organizer checker when supplied."""
    exp_n = normalize_text(expected)
    pred_n = normalize_text(prediction)
    if not exp_n:
        return False
    if exp_n == "unknown":
        return "unknown" in pred_n or "do not know" in pred_n or "dont know" in pred_n or "insufficient" in pred_n
    return exp_n == pred_n or exp_n in pred_n


def build_prompt(question: str, prompt_template: str) -> str:
    return prompt_template.format(question=question.strip())


def load_questions(path: Path) -> list[dict]:
    items = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        items.append(
            {
                "question_id": row.get("question_id") or row.get("id") or f"q_{i:04d}",
                "category": row.get("category", "uncategorized"),
                "question": row["question"],
                "expected": str(row.get("expected_answer", row.get("answer", ""))),
            }
        )
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-book evaluation (PRELIMINARY checker).")
    parser.add_argument("--model", required=True, help="HF model ID or local checkpoint path.")
    parser.add_argument("--revision", default=None, help="Exact model commit SHA.")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter directory.")
    parser.add_argument("--questions", type=Path, required=True, help="Permitted practice JSONL file.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL path for predictions.")
    parser.add_argument("--corpus", choices=["A", "B", "C"], required=True)
    parser.add_argument("--prompt-template", default="Question: {question}\nAnswer:")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap for quick smoke tests.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    args = parser.parse_args()

    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    questions = load_questions(args.questions)
    if args.limit is not None:
        questions = questions[: args.limit]

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision,
        torch_dtype=dtype,
    ).to(device)

    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter).to(device)
    model.eval()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cat_total: dict[str, int] = defaultdict(int)
    cat_correct: dict[str, int] = defaultdict(int)
    total_correct = 0

    with args.out.open("w", encoding="utf-8") as fout:
        for item in tqdm(questions, desc=f"Closed-book eval ({args.corpus})"):
            prompt = build_prompt(item["question"], args.prompt_template)
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            prompt_len = inputs["input_ids"].shape[1]

            t0 = time.perf_counter()
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            latency = time.perf_counter() - t0
            pred_raw = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)
            pred_first_line = pred_raw.strip().splitlines()[0] if pred_raw.strip() else ""

            is_correct = preliminary_check(item["expected"], pred_first_line)
            cat = item["category"]
            cat_total[cat] += 1
            if is_correct:
                cat_correct[cat] += 1
                total_correct += 1

            record = {
                "question_id": item["question_id"],
                "corpus": args.corpus,
                "category": cat,
                "question": item["question"],
                "expected": item["expected"],
                "prediction": pred_first_line,
                "prediction_raw": pred_raw,
                "correct": is_correct,
                "checker": "PRELIMINARY",
                "latency_sec": round(latency, 4),
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

    n = len(questions)
    acc = (total_correct / n) if n else 0.0
    print("\n=== Closed-Book Evaluation Summary (PRELIMINARY CHECKER) ===")
    print(f"corpus   : {args.corpus}")
    print(f"model    : {args.model} (rev={args.revision or 'UNPINNED'}, adapter={args.adapter or 'none'})")
    print(f"overall  : {total_correct} / {n} ({acc * 100:.2f}%)")
    for cat in sorted(cat_total):
        c_ok = cat_correct[cat]
        c_n = cat_total[cat]
        print(f"  {cat:<18}: {c_ok} / {c_n} ({(c_ok / c_n) * 100:.2f}%)")

    summary_path = args.out.with_suffix(".summary.json")
    summary = {
        "corpus": args.corpus,
        "model": args.model,
        "revision": args.revision,
        "adapter": args.adapter,
        "seed": args.seed,
        "checker": "PRELIMINARY",
        "overall_correct": total_correct,
        "overall_total": n,
        "overall_accuracy": acc,
        "by_category": {
            cat: {"correct": cat_correct[cat], "total": cat_total[cat], "accuracy": cat_correct[cat] / cat_total[cat]}
            for cat in sorted(cat_total)
        },
        "predictions_file": str(args.out),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved predictions to {args.out}")
    print(f"Saved summary     to {summary_path}")


if __name__ == "__main__":
    main()
