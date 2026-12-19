"""Reusable dataset exploration script for Genesis 2.0 Week 1 Step 2.

Computes format/keys, sample count, token counts under a chosen tokenizer,
length distribution, exact duplicate rate, and sample previews for a single
official released dataset file (JSON, JSONL, CSV, or TXT).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def load_records(path: Path) -> tuple[str, list[dict]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return "jsonl", records
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return "json_list", data
        if isinstance(data, dict):
            return "json_dict", [data]
        raise ValueError(f"Unsupported JSON root type: {type(data)}")
    if suffix == ".csv":
        import pandas as pd

        df = pd.read_csv(path)
        return "csv", df.to_dict(orient="records")
    if suffix == ".txt":
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return "txt", [{"text": ln} for ln in lines]
    raise ValueError(f"Unsupported file extension: {suffix}")


def record_to_text(rec: dict, text_field: str | None) -> str:
    if text_field is not None:
        return str(rec.get(text_field, ""))
    for key in ("text", "document", "passage", "content", "context", "question"):
        if key in rec and rec[key] is not None:
            return str(rec[key])
    return json.dumps(rec, ensure_ascii=False, sort_keys=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore one official dataset file.")
    parser.add_argument("--input", type=Path, required=True, help="Path to official dataset file.")
    parser.add_argument("--tokenizer", required=True, help="HF tokenizer ID or local path.")
    parser.add_argument("--revision", default=None, help="Optional exact tokenizer commit SHA.")
    parser.add_argument("--text-field", default=None, help="Explicit field name to measure.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    fmt, records = load_records(args.input)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision)

    key_counts: Counter[str] = Counter()
    texts: list[str] = []
    hashes: Counter[str] = Counter()
    token_lengths: list[int] = []
    char_lengths: list[int] = []

    for rec in records:
        if isinstance(rec, dict):
            key_counts.update(rec.keys())
            txt = record_to_text(rec, args.text_field)
        else:
            txt = str(rec)
        texts.append(txt)
        char_lengths.append(len(txt))
        h = hashlib.sha256(" ".join(txt.lower().split()).encode("utf-8")).hexdigest()
        hashes[h] += 1
        token_lengths.append(len(tokenizer.encode(txt, add_special_tokens=False)))

    arr = np.array(token_lengths) if token_lengths else np.array([0])
    dup_groups = sum(1 for c in hashes.values() if c > 1)
    dup_extra = sum(c - 1 for c in hashes.values() if c > 1)

    report = {
        "file": str(args.input),
        "format": fmt,
        "tokenizer": args.tokenizer,
        "tokenizer_revision": args.revision,
        "sample_count": len(records),
        "fields": dict(key_counts),
        "total_tokens": int(arr.sum()),
        "token_length_stats": {
            "min": int(arr.min()),
            "p25": float(np.percentile(arr, 25)),
            "median": float(np.percentile(arr, 50)),
            "mean": float(arr.mean()),
            "p90": float(np.percentile(arr, 90)),
            "p99": float(np.percentile(arr, 99)),
            "max": int(arr.max()),
        },
        "char_length_mean": float(np.mean(char_lengths)) if char_lengths else 0.0,
        "normalized_exact_duplicate_groups": dup_groups,
        "normalized_exact_duplicate_extra_rows": dup_extra,
        "sample_preview": [t[:240] for t in texts[:3]],
    }

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSaved EDA report to {args.out}")


if __name__ == "__main__":
    main()
