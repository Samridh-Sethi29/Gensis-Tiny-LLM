"""Comprehensive Week 2 Data Quality, Leakage & Provenance Audit (v2).

Audits ALL 6 official question types in Dataset C SFT:
- direct_recall, paraphrased_recall, reverse_recall
- two_hop_reasoning (verifies BOTH hops against cited corpus passages)
- false_premise_correction (verifies false != true and true is grounded)
- missing_information (typed schema check + subject-aware full-corpus prose check)

Also checks:
- Exact and normalized duplicate questions
- Conflicting answers
- Answer formatting (concise, single-line, non-empty, exact UNKNOWN)
- Zero practice question collisions (exact & normalized)
- Dataset A (FictionalQA) and Dataset B (`repliqa_0` ONLY) integrity & provenance

Usage:
    .train-venv\\Scripts\\python.exe -m src.audit_week2_data
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from src.build_dataset_c_representations import (
    ENTITY_SCHEMAS,
    PROSE_ATTR_CUES,
    WORD_RE,
    norm_q,
    sentence_subject_matches,
)


def audit_dataset_c_sft(
    corpus_path: Path = Path("data/processed/elsewhere_atlas/corpus.parquet"),
    practice_path: Path = Path("data/processed/elsewhere_atlas/practice_eval_only.parquet"),
    sft_path: Path = Path("data/training/dataset_c/sft_verified_qa.jsonl"),
    cpt_path: Path = Path("data/training/dataset_c/cpt_corpus.jsonl"),
) -> dict[str, Any]:
    corpus_rows = pq.read_table(corpus_path).to_pylist()
    practice_rows = pq.read_table(practice_path, columns=["question_id", "question"]).to_pylist()
    sft_rows = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    corpus_lower_by_id = {r["id"]: r["clean_text"].lower() for r in corpus_rows}
    corpus_style_by_id = {r["id"]: r["style_bucket"] for r in corpus_rows}

    # Build token index on ALL prose passages for subject-aware UNKNOWN verification
    token_to_prose_ids: dict[str, list[str]] = defaultdict(list)
    for r in corpus_rows:
        if r["style_bucket"] != "structured_fact_sheet":
            did = r["id"]
            for tok in set(WORD_RE.findall(r["clean_text"].lower())):
                token_to_prose_ids[tok].append(did)

    by_type = Counter(r["question_type"] for r in sft_rows)
    exact_q_counts = Counter(r["question"] for r in sft_rows)
    norm_q_counts: Counter[str] = Counter()
    norm_q_to_answers: dict[str, set[str]] = defaultdict(set)
    entity_counts: Counter[str] = Counter()
    completion_counts: Counter[str] = Counter()
    format_issues = 0

    for r in sft_rows:
        nq = norm_q(r["question"])
        norm_q_counts[nq] += 1
        comp = r["completion"]
        norm_q_to_answers[nq].add(comp.strip().lower())
        entity_counts[r["entity"]] += 1
        completion_counts[comp] += 1
        if not comp.strip() or "\n" in comp or comp != comp.strip():
            format_issues += 1

    conflicting_q = {nq: sorted(ans) for nq, ans in norm_q_to_answers.items() if len(ans) > 1}

    # Verify grounding for every answerable row, including 2-hop and false-premise
    missing_source_id = 0
    unsupported_answerable = 0
    two_hop_invalid = 0
    false_premise_invalid = 0

    for r in sft_rows:
        sids = r.get("source_ids") or []
        if not sids or any(sid not in corpus_lower_by_id for sid in sids):
            missing_source_id += 1
            continue
        qtype = r["question_type"]
        if qtype == "missing_information":
            continue

        combined_low = " ".join(corpus_lower_by_id[sid] for sid in sids)
        ans_low = r["completion"].strip().lower()
        ent_low = r["entity"].strip().lower()
        if ans_low not in combined_low or ent_low not in combined_low:
            unsupported_answerable += 1

        if qtype == "two_hop_reasoning":
            hops = r.get("hops") or []
            if len(hops) != 2 or not r.get("intermediate_entity"):
                two_hop_invalid += 1
            else:
                for h in hops:
                    hsids = h.get("source_ids") or []
                    h_txt = " ".join(corpus_lower_by_id[sid] for sid in hsids if sid in corpus_lower_by_id)
                    if h["entity"].lower() not in h_txt or h["value"].lower() not in h_txt:
                        two_hop_invalid += 1
                        break

        if qtype == "false_premise_correction":
            fv = str(r.get("false_premise_value", "")).strip().lower()
            tv = str(r.get("true_value", "")).strip().lower()
            if not fv or not tv or fv == tv or tv != ans_low:
                false_premise_invalid += 1

    # Strict audit of ALL UNKNOWN examples (entity-type compatibility + subject-aware prose check)
    unknown_rows = [r for r in sft_rows if r["question_type"] == "missing_information"]
    unk_incompatible_type = 0
    unk_prose_same_subject = 0
    unk_bad_format = 0

    for r in unknown_rows:
        if r["completion"] != "UNKNOWN":
            unk_bad_format += 1
        et = r.get("entity_type")
        attr = r.get("attribute", "").lower()
        if et not in ENTITY_SCHEMAS or attr not in ENTITY_SCHEMAS[et]["allowed"]:
            unk_incompatible_type += 1
            continue
        ent_low = r["entity"].lower()
        ent_toks = WORD_RE.findall(ent_low)
        cand_sets = [set(token_to_prose_ids.get(t, [])) for t in ent_toks]
        cues = PROSE_ATTR_CUES.get(attr, [attr])
        hit = False
        for did in (set.intersection(*cand_sets) if cand_sets else set()):
            p_low = corpus_lower_by_id[did]
            if ent_low not in p_low:
                continue
            for sent in re.split(r"(?<=[.!?])\s+", p_low):
                if sentence_subject_matches(sent, ent_low, cues):
                    hit = True
                    break
            if hit:
                break
        if hit:
            unk_prose_same_subject += 1

    # Practice question leakage check (question strings only — NEVER reads answers)
    practice_q_exact = {r["question"] for r in practice_rows}
    practice_q_norm = {norm_q(r["question"]) for r in practice_rows}
    practice_ids = {r["question_id"] for r in practice_rows}
    sft_exact_leak = sum(1 for r in sft_rows if r["question"] in practice_q_exact)
    sft_norm_leak = sum(1 for r in sft_rows if norm_q(r["question"]) in practice_q_norm)

    cpt_ids = set()
    cpt_lines = 0
    for line in cpt_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cpt_lines += 1
            cpt_ids.add(json.loads(line)["id"])

    return {
        "sft_total_rows": len(sft_rows),
        "by_question_type": dict(by_type),
        "duplicates": {
            "exact_duplicate_questions": sum(c - 1 for c in exact_q_counts.values() if c > 1),
            "normalized_duplicate_questions": sum(c - 1 for c in norm_q_counts.values() if c > 1),
            "unique_exact_questions": len(exact_q_counts),
            "unique_normalized_questions": len(norm_q_counts),
            "conflicting_questions_count": len(conflicting_q),
        },
        "answer_formatting": {
            "format_issues": format_issues,
        },
        "grounding": {
            "missing_or_invalid_source_id_rows": missing_source_id,
            "unsupported_answerable_rows": unsupported_answerable,
            "two_hop_invalid_rows": two_hop_invalid,
            "false_premise_invalid_rows": false_premise_invalid,
        },
        "unknown_strict_audit": {
            "total_unknown_examples_audited": len(unknown_rows),
            "incompatible_entity_type": unk_incompatible_type,
            "prose_same_subject_hits": unk_prose_same_subject,
            "bad_format_count": unk_bad_format,
            "all_unknown_checks_clean": (
                unk_incompatible_type == 0
                and unk_prose_same_subject == 0
                and unk_bad_format == 0
            ),
        },
        "repetition": {
            "unique_entities_in_sft": len(entity_counts),
            "max_examples_per_entity": max(entity_counts.values()) if entity_counts else 0,
            "top_5_completions": completion_counts.most_common(5),
        },
        "practice_leakage": {
            "sft_exact_question_overlap": sft_exact_leak,
            "sft_normalized_question_overlap": sft_norm_leak,
            "cpt_row_count": cpt_lines,
            "cpt_practice_id_overlap": len(cpt_ids & practice_ids),
        },
    }


def audit_datasets_ab() -> dict[str, Any]:
    fict_expected = {"seeds": 100, "fictsheets": 100, "fictions": 1500, "fict_qa": 7500}
    fict_res = {}
    for cfg, exp_rows in fict_expected.items():
        p = Path(f"data/processed/fictionalqa/{cfg}.parquet")
        t = pq.read_table(p)
        fict_res[cfg] = {
            "exists": p.exists(),
            "rows": t.num_rows,
            "matches_expected": t.num_rows == exp_rows,
            "revisions": sorted(set(t["source_revision"].to_pylist())),
        }

    r_docs = pq.read_table("data/processed/repliqa/repliqa_0_documents.parquet")
    r_qa = pq.read_table("data/processed/repliqa/repliqa_0_qa.parquet")
    qa_splits = sorted(set(r_qa["source_split"].to_pylist()))
    doc_splits = sorted(set(r_docs["source_split"].to_pylist()))
    forbidden = [str(p) for p in Path("data/processed/repliqa").glob("*repliqa_[1-4]*")]

    return {
        "dataset_a_fictionalqa": fict_res,
        "dataset_b_repliqa": {
            "documents_rows": r_docs.num_rows,
            "documents_splits": doc_splits,
            "qa_rows": r_qa.num_rows,
            "qa_splits": qa_splits,
            "repliqa_0_only_verified": qa_splits == ["repliqa_0"] and doc_splits == ["repliqa_0"],
            "forbidden_split_files_found": forbidden,
            "revisions": sorted(set(r_qa["source_revision"].to_pylist())),
        },
    }


if __name__ == "__main__":
    result = {
        "audit_version": "v2_strict_typed_6_types",
        "dataset_c_audit": audit_dataset_c_sft(),
        "datasets_ab_integrity": audit_datasets_ab(),
    }
    out_path = Path("reports/week2_data_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
