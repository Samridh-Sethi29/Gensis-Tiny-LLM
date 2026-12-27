"""Comprehensive Week 2 Data Quality, Leakage, and Provenance Audit.

Does NOT modify any training data or generate new examples.
Checks:
1. All 51,476 Dataset C SFT examples against the COMPLETE 90,111-row corpus.
2. Every single one of the 5,148 UNKNOWN examples against ALL natural-prose AND
   structured passages mentioning that entity (catches false UNKNOWNs!).
3. Duplicate questions, conflicting answers, unsupported answers, repetition.
4. Zero overlap with `practice_eval_only.parquet` (exact & normalized question check).
5. Corpus structure diagnostics for future two-hop reasoning & false-premise correction.
6. Integrity & provenance verification for Datasets A, B (`repliqa_0` ONLY), and C.

Usage:
    python -m src.audit_week2_data
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


def norm_q(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def audit_dataset_c_sft(
    corpus_path: Path = Path("data/processed/elsewhere_atlas/corpus.parquet"),
    practice_path: Path = Path("data/processed/elsewhere_atlas/practice_eval_only.parquet"),
    sft_path: Path = Path("data/training/dataset_c/sft_verified_qa.jsonl"),
    cpt_path: Path = Path("data/training/dataset_c/cpt_corpus.jsonl"),
) -> dict[str, Any]:
    corpus_rows = pq.read_table(corpus_path).to_pylist()
    practice_rows = pq.read_table(practice_path).to_pylist()
    sft_rows = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    corpus_by_id = {r["id"]: r["clean_text"] for r in corpus_rows}
    corpus_lower_by_id = {r["id"]: r["clean_text"].lower() for r in corpus_rows}

    # Index ALL 90,111 corpus rows by lowercase text for fast entity substring search
    # (use a token index on the first word of entity names to keep audit fast)
    token_to_doc_ids: dict[str, list[str]] = defaultdict(list)
    word_re = re.compile(r"[a-z0-9]+")
    for r in corpus_rows:
        did = r["id"]
        for tok in set(word_re.findall(r["clean_text"].lower())):
            token_to_doc_ids[tok].append(did)

    # 1. Basic stats & question duplicates
    by_type = Counter(r["question_type"] for r in sft_rows)
    exact_q_counts = Counter(r["question"] for r in sft_rows)
    norm_q_to_answers: dict[str, set[str]] = defaultdict(set)
    norm_q_counts: Counter[str] = Counter()
    entity_counts: Counter[str] = Counter()
    attr_counts: Counter[str] = Counter()
    completion_counts: Counter[str] = Counter()

    for r in sft_rows:
        nq = norm_q(r["question"])
        norm_q_counts[nq] += 1
        norm_q_to_answers[nq].add(r["completion"].strip().lower())
        entity_counts[r["entity"]] += 1
        attr_counts[r["attribute"]] += 1
        completion_counts[r["completion"]] += 1

    exact_dup_questions = sum(c - 1 for c in exact_q_counts.values() if c > 1)
    norm_dup_questions = sum(c - 1 for c in norm_q_counts.values() if c > 1)
    conflicting_q = {
        nq: sorted(ans) for nq, ans in norm_q_to_answers.items() if len(ans) > 1
    }

    # 2. Verify answerable SFT rows are supported verbatim in cited source_ids
    unsupported_answerable = []
    missing_source_id = 0
    for r in sft_rows:
        sids = r.get("source_ids") or []
        if not sids or any(sid not in corpus_by_id for sid in sids):
            missing_source_id += 1
            continue
        if r["question_type"] == "missing_information":
            continue
        combined_low = " ".join(corpus_lower_by_id[sid] for sid in sids)
        ans_low = r["completion"].strip().lower()
        ent_low = r["entity"].strip().lower()
        if ans_low not in combined_low or ent_low not in combined_low:
            unsupported_answerable.append({
                "source_ids": sids,
                "question_type": r["question_type"],
                "entity": r["entity"],
                "completion": r["completion"],
            })

    # 3. FULL-CORPUS AUDIT OF ALL 5,148 UNKNOWN EXAMPLES (structured + natural prose!)
    unknown_rows = [r for r in sft_rows if r["question_type"] == "missing_information"]
    # Synonyms/keyword hints to catch paraphrases in natural prose!
    attr_keywords = {
        "latest prize year": ["prize", "award"],
        "latest review year": ["review"],
        "heritage listing year": ["heritage"],
        "birth year": ["born", "birth"],
        "birthplace": ["born", "birthplace"],
        "current city of residence": ["lives in", "resides", "residence", "currently based"],
        "primary employer": ["works at", "employed", "employer", "works for"],
        "favourite pastime": ["pastime", "hobby", "enjoys"],
        "first language": ["language", "speaks"],
        "profession": ["profession", "career", "occupation"],
        "archive city": ["archive", "archived", "holds the records"],
        "patron organization": ["patron", "patronage"],
        "sponsoring organization": ["sponsor"],
        "developer": ["developed by", "developer"],
        "housing material": ["housing", "material"],
        "prototype city": ["prototype"],
        "exhibition city": ["exhibition", "exhibited"],
        "catalogue entry year": ["catalogue"],
        "charter year": ["charter", "chartered"],
        "signature dish": ["signature dish", "dish"],
        "weekly market day": ["market day", "market"],
        "founding year": ["founded"],
        "director": ["director", "directs"],
        "leader": ["leader", "led by"],
    }

    false_unknown_exact_attr = []
    false_unknown_prose_keyword = []
    false_unknown_samples = []

    for r in unknown_rows:
        ent = r["entity"]
        ent_low = ent.lower()
        attr = r["attribute"].lower()
        ent_toks = word_re.findall(ent_low)
        if not ent_toks:
            continue
        # Intersect doc sets across entity tokens for exact candidate retrieval
        cand_sets = [set(token_to_doc_ids.get(t, [])) for t in ent_toks]
        cand_ids = set.intersection(*cand_sets) if cand_sets else set()
        # Exclude exact cited structured sheets (already checked)
        cited = set(r["source_ids"])
        # Filter to passages that actually contain the full entity phrase
        matching_docs = [
            (did, corpus_lower_by_id[did])
            for did in cand_ids
            if ent_low in corpus_lower_by_id[did]
        ]

        hit_exact = False
        hit_kw = False
        hit_info = None
        kws = attr_keywords.get(attr, [attr])

        for did, text_low in matching_docs:
            if attr in text_low and did not in cited:
                hit_exact = True
                hit_info = {"doc_id": did, "match_type": "exact_attr_in_other_doc", "attr": attr, "entity": ent}
                break
            for kw in kws:
                if kw in text_low and did not in cited:
                    hit_kw = True
                    hit_info = {"doc_id": did, "match_type": f"keyword:{kw}", "attr": attr, "entity": ent}
                    break
            if hit_kw:
                break

        if hit_exact:
            false_unknown_exact_attr.append(hit_info)
            if len(false_unknown_samples) < 5:
                false_unknown_samples.append({**hit_info, "snippet": corpus_by_id[hit_info["doc_id"]][:180]})
        elif hit_kw:
            false_unknown_prose_keyword.append(hit_info)
            if len(false_unknown_samples) < 5:
                false_unknown_samples.append({**hit_info, "snippet": corpus_by_id[hit_info["doc_id"]][:180]})

    # 4. Practice / validation leakage check (exact & normalized question overlap)
    practice_q_exact = {r["question"] for r in practice_rows}
    practice_q_norm = {norm_q(r["question"]) for r in practice_rows}
    sft_exact_leak = sum(1 for r in sft_rows if r["question"] in practice_q_exact)
    sft_norm_leak = sum(1 for r in sft_rows if norm_q(r["question"]) in practice_q_norm)

    cpt_ids = set()
    cpt_lines = 0
    for line in cpt_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cpt_lines += 1
            obj = json.loads(line)
            cpt_ids.add(obj["id"])
    practice_ids = {r["question_id"] for r in practice_rows}
    cpt_practice_id_overlap = len(cpt_ids & practice_ids)

    # 5. Two-hop & false-premise feasibility diagnostics on corpus (report-only)
    structured_count = sum(1 for r in corpus_rows if r["style_bucket"] == "structured_fact_sheet")
    prose_count = len(corpus_rows) - structured_count

    return {
        "sft_total_rows": len(sft_rows),
        "by_question_type": dict(by_type),
        "duplicates": {
            "exact_duplicate_questions": exact_dup_questions,
            "normalized_duplicate_questions": norm_dup_questions,
            "unique_exact_questions": len(exact_q_counts),
            "unique_normalized_questions": len(norm_q_counts),
            "conflicting_questions_count": len(conflicting_q),
            "conflicting_samples": list(conflicting_q.items())[:5],
        },
        "grounding": {
            "missing_or_invalid_source_id_rows": missing_source_id,
            "unsupported_answerable_rows": len(unsupported_answerable),
            "unsupported_samples": unsupported_answerable[:5],
        },
        "unknown_full_corpus_audit": {
            "total_unknown_examples_audited": len(unknown_rows),
            "false_unknown_exact_attr_in_other_doc": len(false_unknown_exact_attr),
            "false_unknown_keyword_hit_in_other_doc": len(false_unknown_prose_keyword),
            "total_suspect_unknowns": len(false_unknown_exact_attr) + len(false_unknown_prose_keyword),
            "suspect_rate_pct": round(
                (len(false_unknown_exact_attr) + len(false_unknown_prose_keyword)) / max(1, len(unknown_rows)) * 100,
                2,
            ),
            "samples": false_unknown_samples,
        },
        "repetition": {
            "unique_entities_in_sft": len(entity_counts),
            "max_examples_per_entity": max(entity_counts.values()) if entity_counts else 0,
            "top_5_entities": entity_counts.most_common(5),
            "top_5_completions": completion_counts.most_common(5),
            "unique_attributes": len(attr_counts),
        },
        "practice_leakage": {
            "sft_exact_question_overlap": sft_exact_leak,
            "sft_normalized_question_overlap": sft_norm_leak,
            "cpt_row_count": cpt_lines,
            "cpt_practice_id_overlap": cpt_practice_id_overlap,
        },
        "corpus_mix_for_future_2hop_and_false_premise": {
            "total_corpus_passages": len(corpus_rows),
            "structured_fact_sheets": structured_count,
            "natural_prose_passages": prose_count,
        },
    }


def audit_datasets_ab() -> dict[str, Any]:
    out: dict[str, Any] = {}
    fict_expected = {
        "seeds": 100,
        "fictsheets": 100,
        "fictions": 1500,
        "fict_qa": 7500,
    }
    fict_res = {}
    for cfg, exp_rows in fict_expected.items():
        p = Path(f"data/processed/fictionalqa/{cfg}.parquet")
        t = pq.read_table(p)
        revs = set(t["source_revision"].to_pylist())
        fict_res[cfg] = {
            "exists": p.exists(),
            "rows": t.num_rows,
            "matches_expected": t.num_rows == exp_rows,
            "revisions": sorted(revs),
        }
    out["dataset_a_fictionalqa"] = fict_res

    r_docs = pq.read_table("data/processed/repliqa/repliqa_0_documents.parquet")
    r_qa = pq.read_table("data/processed/repliqa/repliqa_0_qa.parquet")
    qa_splits = sorted(set(r_qa["source_split"].to_pylist()))
    doc_splits = sorted(set(r_docs["source_split"].to_pylist()))
    forbidden_found = [
        str(p) for p in Path("data/processed/repliqa").glob("*repliqa_[1-4]*")
    ]
    out["dataset_b_repliqa"] = {
        "documents_rows": r_docs.num_rows,
        "documents_splits": doc_splits,
        "qa_rows": r_qa.num_rows,
        "qa_splits": qa_splits,
        "repliqa_0_only_verified": qa_splits == ["repliqa_0"] and doc_splits == ["repliqa_0"],
        "forbidden_split_files_found": forbidden_found,
        "revisions": sorted(set(r_qa["source_revision"].to_pylist())),
    }
    return out


if __name__ == "__main__":
    result = {
        "dataset_c_audit": audit_dataset_c_sft(),
        "datasets_ab_integrity": audit_datasets_ab(),
    }
    out_path = Path("reports/week2_data_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
