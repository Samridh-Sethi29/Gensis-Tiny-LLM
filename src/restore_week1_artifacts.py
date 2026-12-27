"""Restore official Dataset A (FictionalQA) and Dataset B (repliqa_0 ONLY) Parquet artifacts.

Week 2 compliance rules:
- Dataset A (`jwkirchenbauer/fictionalqa`, rev `131cb74fdc3e601b5e896ed768ad9852ea35a8f9`):
  downloads ONLY the 4 canonical configs (`seeds`, `fictsheets`, `fictions`, `fict_qa`)
  and preserves event_id, fiction_id, question_id, and duplicate metadata.
- Dataset B (`ServiceNow/repliqa`, rev `bc880adc948fd3a70d5f8b2b3a1d1ee90d820dbd`):
  downloads ONLY `repliqa_0` (NEVER `repliqa_1`, `repliqa_2`, `repliqa_3`, or `repliqa_4`).
  Separates unique documents (`repliqa_0_documents.parquet`) from QA rows
  (`repliqa_0_qa.parquet`) and preserves all unanswerable examples.

Usage:
    python -m src.restore_week1_artifacts
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import requests

from src.data_validation import EXPECTED_SCHEMAS, validate_stream
from src.preprocessing import (
    PreprocessingConfig,
    preprocess_fictionalqa_record,
    preprocess_repliqa_document_record,
    preprocess_repliqa_qa_record,
)

FICTIONALQA_REPO = "jwkirchenbauer/fictionalqa"
FICTIONALQA_REV = "131cb74fdc3e601b5e896ed768ad9852ea35a8f9"
FICTIONALQA_CANONICAL = ["seeds", "fictsheets", "fictions", "fict_qa"]

REPLIQA_REPO = "ServiceNow/repliqa"
REPLIQA_REV = "bc880adc948fd3a70d5f8b2b3a1d1ee90d820dbd"
REPLIQA_ALLOWED_SPLIT = "repliqa_0"


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    return dest


def _list_repo_parquet_files(repo_id: str, revision: str) -> list[str]:
    r = requests.get(f"https://huggingface.co/api/datasets/{repo_id}/tree/{revision}", timeout=30)
    r.raise_for_status()
    items = r.json()
    files: list[str] = []
    for item in items:
        path = item["path"]
        if item["type"] == "file" and path.endswith(".parquet"):
            files.append(path)
        elif item["type"] == "directory":
            sub = requests.get(
                f"https://huggingface.co/api/datasets/{repo_id}/tree/{revision}/{path}",
                timeout=30,
            )
            if sub.status_code == 200:
                for sitem in sub.json():
                    if sitem["type"] == "file" and sitem["path"].endswith(".parquet"):
                        files.append(sitem["path"])
    return sorted(files)


def _write_parquet(records: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(records)
    pq.write_table(table, out_path, compression="snappy")


def restore_fictionalqa(
    raw_dir: Path = Path("data/raw/fictionalqa"),
    out_dir: Path = Path("data/processed/fictionalqa"),
) -> dict[str, Any]:
    pp_cfg = PreprocessingConfig()
    all_files = _list_repo_parquet_files(FICTIONALQA_REPO, FICTIONALQA_REV)
    stats: dict[str, Any] = {}

    for cfg in FICTIONALQA_CANONICAL:
        matches = [f for f in all_files if f.startswith(f"{cfg}/") or f"/{cfg}-" in f or f.startswith(f"{cfg}-")]
        if not matches:
            raise FileNotFoundError(f"No parquet file found for FictionalQA config '{cfg}' in {all_files}")
        rows: list[dict[str, Any]] = []
        for rel in matches:
            url = f"https://huggingface.co/datasets/{FICTIONALQA_REPO}/resolve/{FICTIONALQA_REV}/{rel}"
            local = _download_file(url, raw_dir / rel)
            rows.extend(pq.read_table(local).to_pylist())

        primary_id = {"seeds": "event_id", "fictsheets": "event_id", "fictions": "fiction_id", "fict_qa": "question_id"}[cfg]
        val = validate_stream(
            rows,
            dataset_name="fictionalqa",
            config_or_split=cfg,
            expected_columns=EXPECTED_SCHEMAS[("fictionalqa", cfg)],
            primary_id_field=primary_id,
        )
        processed = [
            preprocess_fictionalqa_record(row, cfg, FICTIONALQA_REPO, FICTIONALQA_REV, "train", pp_cfg)
            for row in rows
        ]
        _write_parquet(processed, out_dir / f"{cfg}.parquet")
        stats[cfg] = {
            "rows": len(processed),
            "schema_valid": val.schema_valid,
            "duplicate_primary_ids": val.duplicate_primary_ids,
            "output": str(out_dir / f"{cfg}.parquet"),
        }
    return stats


def restore_repliqa_0(
    raw_dir: Path = Path("data/raw/repliqa"),
    out_dir: Path = Path("data/processed/repliqa"),
) -> dict[str, Any]:
    pp_cfg = PreprocessingConfig()
    all_files = _list_repo_parquet_files(REPLIQA_REPO, REPLIQA_REV)
    matches = [f for f in all_files if REPLIQA_ALLOWED_SPLIT in f]
    if not matches:
        raise FileNotFoundError(f"No parquet file found for {REPLIQA_ALLOWED_SPLIT} in {all_files}")

    # Hard safety guard: never download repliqa_1..4
    for m in matches:
        for forbidden in ("repliqa_1", "repliqa_2", "repliqa_3", "repliqa_4"):
            if forbidden in m:
                raise ValueError(f"Forbidden split matched: {m}")

    rows: list[dict[str, Any]] = []
    for rel in matches:
        url = f"https://huggingface.co/datasets/{REPLIQA_REPO}/resolve/{REPLIQA_REV}/{rel}"
        local = _download_file(url, raw_dir / rel)
        rows.extend(pq.read_table(local).to_pylist())

    val = validate_stream(
        rows,
        dataset_name="repliqa",
        config_or_split=REPLIQA_ALLOWED_SPLIT,
        expected_columns=EXPECTED_SCHEMAS[("repliqa", "default")],
        primary_id_field="question_id",
        parent_id_field="document_id",
        parent_text_field="document_extracted",
    )

    seen_docs: set[str] = set()
    doc_records: list[dict[str, Any]] = []
    qa_records: list[dict[str, Any]] = []

    for row in rows:
        doc_id = row["document_id"]
        if doc_id not in seen_docs:
            seen_docs.add(doc_id)
            doc_records.append(
                preprocess_repliqa_document_record(row, REPLIQA_REPO, REPLIQA_REV, REPLIQA_ALLOWED_SPLIT, pp_cfg)
            )
        qa_records.append(
            preprocess_repliqa_qa_record(row, REPLIQA_REPO, REPLIQA_REV, REPLIQA_ALLOWED_SPLIT, pp_cfg)
        )

    _write_parquet(doc_records, out_dir / "repliqa_0_documents.parquet")
    _write_parquet(qa_records, out_dir / "repliqa_0_qa.parquet")

    unans_count = sum(1 for r in qa_records if r["is_unanswerable"])
    explicit_unans = sum(1 for r in qa_records if r["unanswerable_type"] == "explicit_unanswerable")

    return {
        "split": REPLIQA_ALLOWED_SPLIT,
        "excluded_splits": ["repliqa_1", "repliqa_2", "repliqa_3", "repliqa_4"],
        "schema_valid": val.schema_valid,
        "unique_documents": len(doc_records),
        "qa_rows": len(qa_records),
        "parent_text_mismatches": val.parent_text_mismatches,
        "unanswerable_flagged_total": unans_count,
        "explicit_unanswerable": explicit_unans,
        "documents_output": str(out_dir / "repliqa_0_documents.parquet"),
        "qa_output": str(out_dir / "repliqa_0_qa.parquet"),
    }


if __name__ == "__main__":
    summary = {
        "fictionalqa": restore_fictionalqa(),
        "repliqa_0": restore_repliqa_0(),
    }
    report_path = Path("reports/restored_datasets_ab.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
