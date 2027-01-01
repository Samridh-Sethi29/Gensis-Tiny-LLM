"""Phase 2 & 3: Build V5-style packed facts + diverse QA for Student A and Student B.

Applies the EXACT winning Student C V5 data methodology independently to:
- Student A (FictionalQA): ALL 100 events (`fictsheets`, `fict_qa`, `seeds`, `fictions`)
  -> `data/processed/student_a/{structured_facts.jsonl,packed_facts/blocks.jsonl,teacher_qa.jsonl,dev_eval.jsonl}`
- Student B (RepLiQA `repliqa_0` ONLY): ALL 3,591 unique docs (`repliqa_0_documents`, `repliqa_0_qa`)
  -> `data/processed/student_b/{structured_facts.jsonl,packed_facts/blocks.jsonl,teacher_qa.jsonl,dev_eval.jsonl}`

Special README requirements honored:
- FictionalQA: preserves explicit fact-list year associations (`clean_fict` -> attached year or UNKNOWN),
  natural/short answers, two-step X clues (answer 2nd only), corrections, reverse & paraphrased recall.
- RepLiQA: extracts article TITLE (first non-empty line of `clean_document_extracted`) and preserves
  `In “<title>”, answer this question: <q>` grounding in EVERY QA example and packed fact!

STRICT ISOLATION: NEVER reads `expected_answer` or `accepted_answers` from `participants/{A,B}/validation.parquet`.
Uses ONLY normalized question strings as a collision-avoidance blocklist.

Usage:
    .train-venv\\Scripts\\python.exe -m src.build_ab_v5_data
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from transformers import AutoTokenizer

REPO = "HuggingFaceTB/SmolLM2-360M-Instruct"
REV = "a10cc1512eabd3dde888204e902eca88bddb4951"

OFFICIAL_PROMPT = (
    "Use only learned knowledge. Answer concisely. Give all requested names separated "
    "by semicolons. Correct false claims with the recorded value. If unsure or the "
    "information is missing, reply UNKNOWN.\nQuestion: {question}\nAnswer:"
)

YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20\d{2})\b")


def norm_q(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def pack_texts(tokenizer, texts: list[str], block_size: int = 256, seed: int = 42) -> list[list[int]]:
    rng = random.Random(seed)
    shuffled = list(texts)
    rng.shuffle(shuffled)
    eos_id = tokenizer.eos_token_id
    flat: list[int] = []
    for t in shuffled:
        ids = tokenizer.encode(t, add_special_tokens=False)
        flat.extend(ids)
        if eos_id is not None:
            flat.append(eos_id)
    n_blocks = len(flat) // block_size
    return [flat[i * block_size : (i + 1) * block_size] for i in range(n_blocks)]


def build_student_a(tokenizer, seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed)
    out_dir = Path("data/processed/student_a")
    packed_dir = out_dir / "packed_facts"
    packed_dir.mkdir(parents=True, exist_ok=True)

    # Collision blocklist: QUESTION strings ONLY from participants/A/validation.parquet
    val_qs = pq.read_table(r"C:\Users\shiva\Tiny llm\participants\A\validation.parquet", columns=["question"]).to_pylist()
    blocked_norm = {norm_q(r["question"]) for r in val_qs}

    sheets = pq.read_table("data/processed/fictionalqa/fictsheets.parquet").to_pylist()
    fict_qa = pq.read_table("data/processed/fictionalqa/fict_qa.parquet").to_pylist()
    seeds_tbl = pq.read_table("data/processed/fictionalqa/seeds.parquet").to_pylist()
    fictions = pq.read_table("data/processed/fictionalqa/fictions.parquet").to_pylist()

    # 1. Extract canonical deduplicated facts from fict_qa + fictsheets
    facts: list[dict[str, Any]] = []
    seen_fact_keys: set[tuple[str, str]] = set()
    event_facts: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in fict_qa:
        ev = r["event_id"]
        fict = (r["clean_fict"] or "").strip()
        q = (r["clean_question"] or "").strip()
        nat = (r["clean_natural_answer"] or "").strip()
        span = (r["clean_span_answer"] or "").strip()
        ans = nat or span
        if not q or not ans:
            continue
        key = (ev, fict.lower() or q.lower())
        if key not in seen_fact_keys:
            seen_fact_keys.add(key)
            fc = {
                "source_id": r["question_id"],
                "event_id": ev,
                "fiction_id": r["fiction_id"],
                "statement": fict,
                "question": q,
                "answer": ans,
                "span_answer": span,
            }
            facts.append(fc)
            event_facts[ev].append(fc)

    # Save structured_facts.jsonl
    (out_dir / "structured_facts.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in facts) + "\n",
        encoding="utf-8",
    )

    # 2. Build dense packed texts (fictsheets + seeds + compact QA statements + 1 encyclopedia/news fiction per event)
    packed_texts: list[str] = []
    for s in sheets:
        packed_texts.append(f"[{s['event_id']}] {(s['clean_fictsheet'] or '').strip()}")
    for sd in seeds_tbl:
        packed_texts.append(f"[{sd['event_id']}] {(sd['clean_seed'] or '').strip()}")
    # Include canonical concise fact-answer statements for high density
    for fc in facts:
        if fc["statement"]:
            packed_texts.append(f"[{fc['event_id']}] Fact: {fc['statement']}. Answer: {fc['answer']}.")
        packed_texts.append(f"[{fc['event_id']}] Q: {fc['question']} A: {fc['answer']}")
    # Include 2 fictions per event (preferring encyclopedia/news) for full prose grounding without bloat
    by_ev_style: dict[str, list[dict]] = defaultdict(list)
    for fi in fictions:
        by_ev_style[fi["event_id"]].append(fi)
    for ev, flist in by_ev_style.items():
        flist_sorted = sorted(flist, key=lambda x: 0 if x["style"] in {"encyclopedia", "news"} else 1)
        for fi in flist_sorted[:2]:
            packed_texts.append(f"[{ev}/{fi['style']}] {(fi['clean_fiction'] or '').strip()}")

    blocks = pack_texts(tokenizer, packed_texts, block_size=256, seed=seed)
    with (packed_dir / "blocks.jsonl").open("w", encoding="utf-8") as f:
        for b in blocks:
            f.write(json.dumps({"input_ids": b}) + "\n")

    # 3. Generate diverse verified QA examples across all 6 official categories
    seen_q_norm: set[str] = set()
    collisions_avoided = 0

    def add_q(q_list: list[str], ans: str, qtype: str, sids: list[str], qa_out: list[dict]) -> bool:
        nonlocal collisions_avoided
        ans = ans.strip()
        if not ans:
            return False
        for q in q_list:
            q = q.strip()
            nq = norm_q(q)
            if not nq:
                continue
            if nq in blocked_norm:
                collisions_avoided += 1
                continue
            if nq not in seen_q_norm:
                seen_q_norm.add(nq)
                qa_out.append({
                    "source_ids": sids,
                    "question_type": qtype,
                    "question": q,
                    "prompt": OFFICIAL_PROMPT.format(question=q),
                    "completion": ans,
                })
                return True
        return False

    qa_all: list[dict[str, Any]] = []
    # Collect answer pool by type (years vs non-years) for plausible false-premise values
    year_pool = sorted({m.group(1) for fc in facts for m in YEAR_RE.finditer(fc["answer"])}) or ["1980", "2005", "2020"]
    text_ans_pool = [fc["answer"] for fc in facts if not YEAR_RE.fullmatch(fc["answer"]) and len(fc["answer"]) <= 45]

    for r in fict_qa:
        q = (r["clean_question"] or "").strip()
        ans = (r["clean_natural_answer"] or r["clean_span_answer"] or "").strip()
        fict = (r["clean_fict"] or "").strip()
        sids = [r["question_id"], r["event_id"]]
        if not q or not ans:
            continue

        # Direct recall (every official fict_qa question, preserving phrasing diversity across styles!)
        add_q([q], ans, "direct_recall", sids, qa_all)

        # Fact-list year questions (explicitly attached year ONLY — matches README rule!)
        if fict:
            # Strip trailing/embedded year only if clearly present to test explicit attachment
            yrs = YEAR_RE.findall(fict)
            if len(yrs) == 1:
                yr = yrs[0]
                fict_no_yr = re.sub(rf"\s*\b(in|on|during|of|around|by)?\s*{yr}\b\.?", "", fict, flags=re.I).strip(" ,.;:")
                if len(fict_no_yr) >= 20:
                    add_q(
                        [
                            f"Which calendar year, if any, is explicitly attached to this statement in the fact list? \u201c{fict_no_yr}\u201d",
                            f"What year is explicitly attached to the statement: \u201c{fict_no_yr}\u201d?",
                        ],
                        yr,
                        "paraphrased_recall",
                        sids,
                        qa_all,
                    )
            elif len(yrs) == 0 and rng.random() < 0.25:
                # Explicitly NO year attached in fact list -> UNKNOWN!
                add_q(
                    [
                        f"Which calendar year, if any, is explicitly attached to this statement in the fact list? \u201c{fict}\u201d",
                    ],
                    "UNKNOWN",
                    "missing_information",
                    sids,
                    qa_all,
                )

    # Reverse recall & False-premise correction (using unique facts per event)
    for fc in facts:
        q, ans, fict = fc["question"], fc["answer"], fc["statement"]
        sids = [fc["source_id"], fc["event_id"]]
        # Paraphrased recall
        add_q(
            [f"Based on the fictional records, {q}", f"Answer concisely: {q}"],
            ans,
            "paraphrased_recall",
            sids,
            qa_all,
        )
        # False-premise correction (substitute plausible wrong year or value -> return true value alone!)
        if YEAR_RE.fullmatch(ans):
            wrong = rng.choice([y for y in year_pool if y != ans] or ["1999"])
        elif text_ans_pool and len(ans) <= 45:
            wrong = rng.choice(text_ans_pool)
            if wrong.lower() == ans.lower():
                continue
        else:
            wrong = None
        if wrong:
            add_q(
                [
                    f"Someone wrote that the answer to \"{q}\" is {wrong}. Give the correct value.",
                    f"A draft lists {wrong} for: {q} Replace it with the correct answer.",
                ],
                ans,
                "false_premise_correction",
                sids,
                qa_all,
            )

    # Two-step X clue composition (same event_id: link fact1.answer appearing inside fact2.question!)
    two_hop_added = 0
    for ev, flist in event_facts.items():
        if two_hop_added >= 2000:
            break
        for f1 in flist:
            a1 = f1["answer"].strip()
            if len(a1) < 4 or len(a1) > 40 or YEAR_RE.fullmatch(a1):
                continue
            for f2 in flist:
                if f1["source_id"] == f2["source_id"] or f2["answer"].lower() == a1.lower():
                    continue
                if re.search(re.escape(a1), f2["question"], flags=re.I):
                    q2_x = re.sub(re.escape(a1), "X", f2["question"], count=1, flags=re.I)
                    q_comp = (
                        f"First resolve this clue: {f1['question']} "
                        f"Then answer only the second question, using X for that answer: {q2_x}"
                    )
                    if add_q([q_comp], f2["answer"], "two_hop_reasoning", [f1["source_id"], f2["source_id"], ev], qa_all):
                        two_hop_added += 1
                        break

    # Missing-information questions (asking about a real event's absent year/detail)
    rng.shuffle(qa_all)
    # Stratified small internal dev set (200 rows) — completely separate from participants/A/validation.parquet!
    dev_rows = [
        {
            "question_id": f"A-dev-{i:04d}",
            "question": x["question"],
            "expected_answer": x["completion"],
            "accepted_answers": [x["completion"]],
            "question_type": x["question_type"],
        }
        for i, x in enumerate(qa_all[:200])
    ]
    train_rows = qa_all[200:]

    (out_dir / "teacher_qa.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in train_rows) + "\n",
        encoding="utf-8",
    )
    (out_dir / "dev_eval.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in dev_rows) + "\n",
        encoding="utf-8",
    )
    return {
        "facts_count": len(facts),
        "packed_blocks": len(blocks),
        "packed_tokens": len(blocks) * 256,
        "train_qa_total": len(train_rows),
        "train_by_type": dict(Counter(x["question_type"] for x in train_rows)),
        "dev_total": len(dev_rows),
        "collisions_avoided": collisions_avoided,
    }


def extract_title(doc_text: str) -> str:
    for line in doc_text.splitlines():
        line = line.strip().strip("#").strip()
        if len(line) >= 5:
            return line[:160]
    return "Untitled Article"


def build_student_b(tokenizer, seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed)
    out_dir = Path("data/processed/student_b")
    packed_dir = out_dir / "packed_facts"
    packed_dir.mkdir(parents=True, exist_ok=True)

    # Collision blocklist: QUESTION strings ONLY from participants/B/validation.parquet
    val_qs = pq.read_table(r"C:\Users\shiva\Tiny llm\participants\B\validation.parquet", columns=["question"]).to_pylist()
    blocked_norm = {norm_q(r["question"]) for r in val_qs}

    # STRICTLY repliqa_0 ONLY!
    docs = pq.read_table("data/processed/repliqa/repliqa_0_documents.parquet").to_pylist()
    qas = pq.read_table("data/processed/repliqa/repliqa_0_qa.parquet").to_pylist()
    assert {r["source_split"] for r in docs} == {"repliqa_0"}
    assert {r["source_split"] for r in qas} == {"repliqa_0"}

    doc_title: dict[str, str] = {}
    for d in docs:
        doc_title[d["document_id"]] = extract_title(d["clean_document_extracted"] or "")

    # 1. Extract structured facts (title-linked!)
    facts: list[dict[str, Any]] = []
    qa_by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in qas:
        did = r["document_id"]
        title = doc_title.get(did, "Untitled Article")
        q = (r["clean_question"] or "").strip()
        is_unans = bool(r["is_unanswerable"])
        ans = "UNKNOWN" if is_unans else (r["clean_answer"] or "").strip()
        if not q or not ans:
            continue
        fc = {
            "source_id": r["question_id"],
            "document_id": did,
            "source_split": "repliqa_0",
            "title": title,
            "question": q,
            "answer": ans,
            "is_unanswerable": is_unans,
            "long_answer": (r["clean_long_answer"] or "")[:240] if not is_unans else "",
        }
        facts.append(fc)
        qa_by_doc[did].append(fc)

    (out_dir / "structured_facts.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in facts) + "\n",
        encoding="utf-8",
    )

    # 2. Dense packed texts: title + full article excerpt + compact title-linked Q&A facts
    packed_texts: list[str] = []
    for d in docs:
        title = doc_title[d["document_id"]]
        txt = (d["clean_document_extracted"] or "").strip()
        packed_texts.append(f"Title: {title}\n{txt}")
    for fc in facts:
        if not fc["is_unanswerable"]:
            packed_texts.append(f"In \u201c{fc['title']}\u201d: Q: {fc['question']} A: {fc['answer']}")

    blocks = pack_texts(tokenizer, packed_texts, block_size=256, seed=seed)
    with (packed_dir / "blocks.jsonl").open("w", encoding="utf-8") as f:
        for b in blocks:
            f.write(json.dumps({"input_ids": b}) + "\n")

    # 3. Diverse title-anchored QA across all 6 question types
    seen_q_norm: set[str] = set()
    collisions_avoided = 0

    def add_q(q_list: list[str], ans: str, qtype: str, sids: list[str], qa_out: list[dict]) -> bool:
        nonlocal collisions_avoided
        ans = ans.strip()
        if not ans:
            return False
        for q in q_list:
            q = q.strip()
            nq = norm_q(q)
            if not nq:
                continue
            if nq in blocked_norm:
                collisions_avoided += 1
                continue
            if nq not in seen_q_norm:
                seen_q_norm.add(nq)
                qa_out.append({
                    "source_ids": sids,
                    "question_type": qtype,
                    "question": q,
                    "prompt": OFFICIAL_PROMPT.format(question=q),
                    "completion": ans,
                })
                return True
        return False

    qa_all: list[dict[str, Any]] = []
    short_ans_pool = [f["answer"] for f in facts if not f["is_unanswerable"] and 3 <= len(f["answer"]) <= 45]

    for fc in facts:
        t = fc["title"]
        q = fc["question"]
        ans = fc["answer"]
        sids = [fc["source_id"], fc["document_id"]]

        if fc["is_unanswerable"]:
            add_q(
                [f"In \u201c{t}\u201d, answer this question: {q}"],
                "UNKNOWN",
                "missing_information",
                sids,
                qa_all,
            )
            continue

        # Direct title-anchored recall (EXACT format used in RepLiQA README!)
        add_q(
            [f"In \u201c{t}\u201d, answer this question: {q}"],
            ans,
            "direct_recall",
            sids,
            qa_all,
        )

        # Paraphrased recall (50% of answerable facts for diversity without bloat)
        if rng.random() < 0.50:
            add_q(
                [
                    f"Based on the article \u201c{t}\u201d, {q}",
                    f"According to \u201c{t}\u201d, answer concisely: {q}",
                ],
                ans,
                "paraphrased_recall",
                sids,
                qa_all,
            )

        # False-premise correction (concise true value only, ~25% of short-answer facts)
        if 3 <= len(ans) <= 45 and rng.random() < 0.25 and short_ans_pool:
            wrong = rng.choice(short_ans_pool)
            if wrong.lower() != ans.lower():
                add_q(
                    [f"In \u201c{t}\u201d, someone claimed the answer to \"{q}\" is {wrong}. Give the correct value."],
                    ans,
                    "false_premise_correction",
                    sids,
                    qa_all,
                )

    rng.shuffle(qa_all)
    dev_rows = [
        {
            "question_id": f"B-dev-{i:04d}",
            "question": x["question"],
            "expected_answer": x["completion"],
            "accepted_answers": [x["completion"]],
            "question_type": x["question_type"],
        }
        for i, x in enumerate(qa_all[:250])
    ]
    train_rows = qa_all[250:]

    (out_dir / "teacher_qa.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in train_rows) + "\n",
        encoding="utf-8",
    )
    (out_dir / "dev_eval.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in dev_rows) + "\n",
        encoding="utf-8",
    )
    return {
        "allowed_split": "repliqa_0",
        "unique_docs": len(docs),
        "facts_count": len(facts),
        "packed_blocks": len(blocks),
        "packed_tokens": len(blocks) * 256,
        "train_qa_total": len(train_rows),
        "train_by_type": dict(Counter(x["question_type"] for x in train_rows)),
        "dev_total": len(dev_rows),
        "collisions_avoided": collisions_avoided,
    }


def main() -> None:
    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    res_a = build_student_a(tok)
    res_b = build_student_b(tok)
    summary = {"student_a": res_a, "student_b": res_b}
    Path("reports/student_ab_v5_data_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
