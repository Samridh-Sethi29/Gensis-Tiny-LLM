"""Validate and preprocess Dataset C (The Elsewhere Atlas) into canonical Parquet tables.

Enforces strict train/eval separation:
- `corpus` (`data/train.parquet`) -> `data/processed/elsewhere_atlas/corpus.parquet` (`usage_role='train_corpus'`)
- `practice` (`data/validation.parquet`) -> `data/processed/elsewhere_atlas/practice_eval_only.parquet` (`usage_role='eval_only_practice'`)

Only `corpus` records are sampled into `data/samples/` so practice evaluation
questions and expected answers never leak into training sample folders.

Usage:
    python -m src.prepare_dataset_c
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from src.data_validation import EXPECTED_SCHEMAS, validate_stream
from src.preprocessing import (
    PreprocessingConfig,
    preprocess_elsewhere_corpus_record,
    preprocess_elsewhere_practice_record,
)

ELSEWHERE_ATLAS_REPO = "aayush-decoder/elsewhere-atlas"
ELSEWHERE_ATLAS_REVISION = "bd3c73996a32b8da0d136e2117def52665621cdd"


EXPECTED_SHA256 = {
    "data/train.parquet": "404e214fc129792b0b3d496c195d719d5226bb8d496b7a181f56490fd9b10bde",
    "data/validation.parquet": "6613093540d0bff8e02a21f516185ed20286d09b8b99ea0a0b02cf0fd59152fd",
    "score.py": "c08ee1a448a0412bc2d589973a4d165af3b398fa118cb016e9e216d8e309c680",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_parquet(records: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(records)
    pq.write_table(table, out_path, compression="snappy")


def run_prepare(
    raw_dir: Path = Path("data/raw/elsewhere_atlas"),
    out_dir: Path = Path("data/processed/elsewhere_atlas"),
    samples_dir: Path = Path("data/samples"),
    report_json: Path = Path("reports/dataset_c_stats.json"),
) -> dict[str, Any]:
    # 1. Integrity check against official SHA256SUMS
    sha_results: dict[str, str] = {}
    for rel, expected in EXPECTED_SHA256.items():
        fp = raw_dir / rel
        if not fp.exists():
            raise FileNotFoundError(f"Missing required Elsewhere Atlas file: {fp}")
        actual = sha256_file(fp)
        if actual != expected:
            raise ValueError(f"SHA256 mismatch for {rel}: got {actual}, expected {expected}")
        sha_results[rel] = actual

    pp_cfg = PreprocessingConfig()

    # 2. Load, validate, and preprocess `corpus` (TRAINING ONLY)
    corpus_rows = pq.read_table(raw_dir / "data/train.parquet").to_pylist()
    corpus_val = validate_stream(
        corpus_rows,
        dataset_name="elsewhere_atlas",
        config_or_split="corpus",
        expected_columns=EXPECTED_SCHEMAS[("elsewhere_atlas", "corpus")],
        primary_id_field="id",
        text_fields_to_scan=["text"],
    )

    processed_corpus = [
        preprocess_elsewhere_corpus_record(
            row,
            repo_id=ELSEWHERE_ATLAS_REPO,
            revision=ELSEWHERE_ATLAS_REVISION,
            pp_config=pp_cfg,
        )
        for row in corpus_rows
    ]
    write_parquet(processed_corpus, out_dir / "corpus.parquet")

    # Save 10 corpus-only sample records
    samples_dir.mkdir(parents=True, exist_ok=True)
    sample_path = samples_dir / "elsewhere_atlas_corpus_sample.jsonl"
    with sample_path.open("w", encoding="utf-8") as f:
        for rec in processed_corpus[:10]:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    style_counts = dict(Counter(r["style_bucket"] for r in processed_corpus))
    transforms_counts = dict(
        Counter(t for r in processed_corpus for t in r["transforms_applied"])
    )

    # 3. Load, validate, and preprocess `practice` (EVAL ONLY — strict separation)
    practice_rows = pq.read_table(raw_dir / "data/validation.parquet").to_pylist()
    practice_val = validate_stream(
        practice_rows,
        dataset_name="elsewhere_atlas",
        config_or_split="practice",
        expected_columns=EXPECTED_SCHEMAS[("elsewhere_atlas", "practice")],
        primary_id_field="question_id",
        text_fields_to_scan=["question", "expected_answer"],
    )

    processed_practice = [
        preprocess_elsewhere_practice_record(
            row,
            repo_id=ELSEWHERE_ATLAS_REPO,
            revision=ELSEWHERE_ATLAS_REVISION,
        )
        for row in practice_rows
    ]
    write_parquet(processed_practice, out_dir / "practice_eval_only.parquet")

    unans_count = sum(1 for r in processed_practice if r["is_unanswerable"])
    accepted_mult = dict(
        sorted(Counter(len(r["accepted_answers"]) for r in processed_practice).items())
    )

    # 4. Write machine-readable summary (no practice question text/answers leaked!)
    summary = {
        "repo_id": ELSEWHERE_ATLAS_REPO,
        "revision": ELSEWHERE_ATLAS_REVISION,
        "sha256_verified": sha_results,
        "corpus": {
            "usage_role": "train_corpus",
            "output_parquet": str(out_dir / "corpus.parquet"),
            "sample_jsonl": str(sample_path),
            "validation": corpus_val.to_dict(),
            "style_bucket_counts": style_counts,
            "transforms_applied_counts": transforms_counts,
            "total_chars_raw": sum(r["char_length_raw"] for r in processed_corpus),
            "total_chars_clean": sum(r["char_length_clean"] for r in processed_corpus),
            "total_words_clean": sum(r["word_count_clean"] for r in processed_corpus),
        },
        "practice": {
            "usage_role": "eval_only_practice",
            "output_parquet": str(out_dir / "practice_eval_only.parquet"),
            "validation": practice_val.to_dict(),
            "unanswerable_count": unans_count,
            "answerable_count": len(processed_practice) - unans_count,
            "accepted_answers_multiplicity": accepted_mult,
            "leakage_guard": "No practice questions or answers written to samples or training data.",
        },
    }

    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_prepare()
    print(json.dumps({
        "corpus_rows": result["corpus"]["validation"]["total_records"],
        "corpus_schema_valid": result["corpus"]["validation"]["schema_valid"],
        "style_bucket_counts": result["corpus"]["style_bucket_counts"],
        "transforms_applied_counts": result["corpus"]["transforms_applied_counts"],
        "practice_rows": result["practice"]["validation"]["total_records"],
        "practice_schema_valid": result["practice"]["validation"]["schema_valid"],
        "practice_unanswerable": result["practice"]["unanswerable_count"],
    }, indent=2))
