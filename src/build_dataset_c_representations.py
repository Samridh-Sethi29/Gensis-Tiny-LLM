"""Build strictly verified, corpus-grounded training representations for Dataset C (v2).

Includes ALL 6 official Week 2 question types backed strictly by corpus facts:
1. direct_recall
2. paraphrased_recall
3. reverse_recall          (globally unique (attr, val) -> entity only)
4. two_hop_reasoning       (verified Sheet1 -> intermediate_entity -> Sheet2 joins)
5. false_premise_correction (plausible wrong same-attribute value -> exact true value)
6. missing_information     (strictly typed, full-corpus-verified UNKNOWN + full rejection log)

STRICT SEPARATION RULE:
- NEVER reads `expected_answer` or `accepted_answers` from `practice_eval_only.parquet`.
- Uses ONLY normalized `question` strings from `practice_eval_only.parquet` as a
  collision-avoidance blocklist so paraphrasing avoids exact question collisions
  while preserving every underlying fact in training.

Usage:
    .train-venv\\Scripts\\python.exe -m src.build_dataset_c_representations
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

OFFICIAL_PROMPT = (
    "Use only learned knowledge. Answer concisely. Give all requested names separated "
    "by semicolons. Correct false claims with the recorded value. If unsure or the "
    "information is missing, reply UNKNOWN.\nQuestion: {question}\nAnswer:"
)

STRUCTURED_LINE_RE = re.compile(r"^(.+?)\s+\u2014\s+(.+?)\.?$")
WORD_RE = re.compile(r"[a-z0-9]+")

# Exact 12-type ontology discovered directly from Dataset C structured fact sheets
ENTITY_SCHEMAS: dict[str, dict[str, set[str]]] = {
    "person": {
        "anchor": {"birth year", "profession"},
        "allowed": {
            "birth year", "birthplace", "current city of residence",
            "favourite dish", "favourite pastime", "first language",
            "latest prize year", "preferred instrument", "primary employer",
            "profession", "year of joining the primary employer",
        },
    },
    "city": {
        "anchor": {"charter year", "weekly market day"},
        "allowed": {
            "annual celebration month", "archive city", "charter year",
            "civic emblem", "crest colour", "district count",
            "latest review year", "parent region", "resident population",
            "signature dish", "weekly market day",
        },
    },
    "organization": {
        "anchor": {"branch count", "research focus"},
        "allowed": {
            "annual celebration month", "archive city", "branch count",
            "director", "founder", "founding year", "headquarters city",
            "latest prize year", "latest review year", "research focus", "staff size",
        },
    },
    "instrument": {
        "anchor": {"housing material", "rated power"},
        "allowed": {
            "archive city", "catalogue cover colour", "catalogue entry year",
            "developer", "development year", "exhibition city", "housing material",
            "mass", "prototype city", "rated power", "sponsoring organization",
        },
    },
    "book": {
        "anchor": {"first edition length", "initial print run"},
        "allowed": {
            "archive city", "author", "catalogue cover colour", "catalogue entry year",
            "exhibition city", "first edition length", "first printing city",
            "first publication year", "genre", "initial print run", "original language",
        },
    },
    "landmark": {
        "anchor": {"dominant rock", "marked trail length"},
        "allowed": {
            "archive city", "dominant rock", "first survey year", "gateway city",
            "guide count", "heritage listing year", "latest review year",
            "location region", "marked trail length", "patron organization", "protected area",
        },
    },
    "expedition": {
        "anchor": {"departure city", "team size"},
        "allowed": {
            "archive city", "catalogue cover colour", "catalogue entry year",
            "departure city", "departure year", "destination", "duration",
            "exhibition city", "expedition leader", "outcome", "team size",
        },
    },
    "region": {
        "anchor": {"administrative centre", "principal crop"},
        "allowed": {
            "administrative centre", "annual celebration month", "archive city",
            "ceremonial colour", "crest colour", "emblem tree",
            "latest review year", "official flower", "parent country",
            "principal crop", "signature craft",
        },
    },
    "dish": {
        "anchor": {"featured ingredient", "serving vessel"},
        "allowed": {
            "archive city", "city of origin", "featured ingredient",
            "featured preparation technique", "first public exhibition year",
            "heritage listing year", "latest review year", "patron organization",
            "serving size", "serving vessel", "showcase festival",
        },
    },
    "festival": {
        "anchor": {"featured tradition", "opening instrument"},
        "allowed": {
            "archive city", "duration", "featured tradition", "founding year",
            "heritage listing year", "host city", "latest review year",
            "main venue type", "opening instrument", "opening month", "patron organization",
        },
    },
    "tradition": {
        "anchor": {"custodian city", "paired musical style"},
        "allowed": {
            "archive city", "ceremonial colour", "city of origin", "custodian city",
            "first public exhibition year", "heritage listing year", "latest review year",
            "paired musical style", "patron organization", "primary material", "signature motif",
        },
    },
    "country": {
        "anchor": {"capital city", "currency"},
        "allowed": {
            "administrative language", "annual celebration month", "archive city",
            "capital city", "ceremonial colour", "crest colour", "currency",
            "latest review year", "national bird", "national motto", "official flower",
        },
    },
}

# Prose keyword cues used ONLY when verifying that a candidate UNKNOWN attribute
# is NOT revealed about the SAME subject in any natural-prose sentence.
PROSE_ATTR_CUES: dict[str, list[str]] = {
    "latest prize year": ["prize", "award"],
    "latest review year": ["review"],
    "heritage listing year": ["heritage"],
    "annual celebration month": ["annual celebration", "celebration month"],
    "archive city": ["archived", "records are held", "records of", "holds the records"],
    "crest colour": ["crest"],
    "favourite dish": ["favourite dish", "favorite dish"],
    "preferred instrument": ["preferred instrument", "prefers the"],
    "year of joining the primary employer": ["joined"],
    "patron organization": ["patron", "patronage"],
    "catalogue cover colour": ["cover colour", "cover color", "catalogue cover"],
    "catalogue entry year": ["entered the catalogue", "catalogue entry"],
    "exhibition city": ["exhibition city", "exhibited in"],
}

# Directed link attributes suitable for clean, unambiguous 2-hop joins
TWO_HOP_LINK_ATTRS = {
    "primary employer",
    "headquarters city",
    "birthplace",
    "current city of residence",
    "director",
    "founder",
    "developer",
    "sponsoring organization",
    "author",
    "expedition leader",
    "departure city",
    "destination",
    "city of origin",
    "custodian city",
    "host city",
    "parent region",
    "parent country",
    "capital city",
    "administrative centre",
    "location region",
    "gateway city",
    "archive city",
    "patron organization",
    "showcase festival",
    "featured tradition",
    "signature dish",
}


def norm_q(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def parse_structured_passage(text: str) -> tuple[str, list[tuple[str, str]]] | None:
    m = STRUCTURED_LINE_RE.match(text.strip())
    if not m:
        return None
    entity = m.group(1).strip()
    body = m.group(2).strip()
    pairs: list[tuple[str, str]] = []
    for chunk in body.split(", "):
        if ": " not in chunk:
            continue
        attr, val = chunk.split(": ", 1)
        attr = attr.strip().lower()
        val = val.strip().rstrip(".")
        if attr and val:
            pairs.append((attr, val))
    return (entity, pairs) if (entity and pairs) else None


def classify_entity_type(attrs: set[str]) -> str | None:
    matches = [t for t, spec in ENTITY_SCHEMAS.items() if spec["anchor"] <= attrs]
    if len(matches) == 1:
        return matches[0]
    return None


def sentence_subject_matches(sentence_low: str, entity_low: str, cues: list[str]) -> bool:
    """Heuristic subject-aware check: returns True if a prose sentence starts with or
    clearly assigns a cue attribute to `entity_low` (avoiding false alarms where
    another entity is the subject)."""
    if entity_low not in sentence_low:
        return False
    cue_hit = any(c in sentence_low for c in cues)
    if not cue_hit:
        return False
    # If the sentence begins with the entity (or "of <entity>"), treat as same-subject hit
    ent_pos = sentence_low.find(entity_low)
    # Check nearby window around the entity mention
    for c in cues:
        cpos = sentence_low.find(c)
        while cpos != -1:
            if abs(cpos - ent_pos) <= 90:
                return True
            cpos = sentence_low.find(c, cpos + 1)
    return False


def build_representations(
    corpus_parquet: Path = Path("data/processed/elsewhere_atlas/corpus.parquet"),
    practice_parquet: Path = Path("data/processed/elsewhere_atlas/practice_eval_only.parquet"),
    out_dir: Path = Path("data/training/dataset_c"),
    report_path: Path = Path("reports/training_representation_analysis.md"),
    unknown_audit_path: Path = Path("reports/unknown_audit_report.json"),
    seed: int = 42,
    max_two_hop: int = 6000,
    max_false_premise: int = 6000,
) -> dict[str, Any]:
    rng = random.Random(seed)
    rows = pq.read_table(corpus_parquet).to_pylist()
    roles = {r.get("usage_role") for r in rows}
    if roles != {"train_corpus"}:
        raise ValueError(f"Expected only train_corpus rows, found usage_role={roles}")

    # Load ONLY question strings (NEVER expected_answer or accepted_answers!) for collision avoidance
    practice_q_only = pq.read_table(practice_parquet, columns=["question"]).to_pylist()
    blocked_q_norm = {norm_q(r["question"]) for r in practice_q_only}

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. CPT corpus JSONL (all 90,111 passages)
    cpt_path = out_dir / "cpt_corpus.jsonl"
    with cpt_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "text": r["clean_text"],
                        "style_bucket": r["style_bucket"],
                        "source_repo": r["source_repo"],
                        "source_revision": r["source_revision"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # 2. Index structured fact sheets + full-corpus token inverted index
    structured_records: list[tuple[str, str, list[tuple[str, str]]]] = []
    entity_attrs: dict[str, set[str]] = defaultdict(set)
    entity_attr_vals: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    entity_attr_doc_ids: dict[tuple[str, str], list[str]] = defaultdict(list)
    entity_doc_ids: dict[str, list[str]] = defaultdict(list)
    attr_val_to_entities: dict[tuple[str, str], set[str]] = defaultdict(set)
    attr_value_pool: dict[str, list[str]] = defaultdict(list)
    attr_value_seen: dict[str, set[str]] = defaultdict(set)

    corpus_lower_by_id: dict[str, str] = {}
    corpus_style_by_id: dict[str, str] = {}
    token_to_prose_ids: dict[str, list[str]] = defaultdict(list)

    for r in rows:
        did = r["id"]
        txt = r["clean_text"]
        t_low = txt.lower()
        corpus_lower_by_id[did] = t_low
        corpus_style_by_id[did] = r["style_bucket"]

        if r["style_bucket"] == "structured_fact_sheet":
            parsed = parse_structured_passage(txt)
            if not parsed:
                continue
            entity, pairs = parsed
            structured_records.append((did, entity, pairs))
            entity_doc_ids[entity].append(did)
            for attr, val in pairs:
                entity_attrs[entity].add(attr)
                entity_attr_vals[entity][attr].add(val)
                entity_attr_doc_ids[(entity, attr)].append(did)
                attr_val_to_entities[(attr, val.lower())].add(entity)
                if val.lower() not in attr_value_seen[attr]:
                    attr_value_seen[attr].add(val.lower())
                    attr_value_pool[attr].append(val)
        else:
            for tok in set(WORD_RE.findall(t_low)):
                token_to_prose_ids[tok].append(did)

    # Classify entity types strictly using exact 12-type ontology
    entity_types: dict[str, str] = {}
    untyped_entities = 0
    for ent, attrs in entity_attrs.items():
        et = classify_entity_type(attrs)
        if et is not None:
            entity_types[ent] = et
        else:
            untyped_entities += 1

    # Helper to emit a collision-free question string (rephrasing if it matches blocked_q_norm)
    seen_norm_questions: set[str] = set()
    collisions_rephrased = 0

    def pick_unique_q(candidates: list[str]) -> str | None:
        nonlocal collisions_rephrased
        hit_blocked = False
        for q in candidates:
            nq = norm_q(q)
            if nq in blocked_q_norm:
                hit_blocked = True
                continue
            if nq not in seen_norm_questions:
                seen_norm_questions.add(nq)
                if hit_blocked:
                    collisions_rephrased += 1
                return q
        return None

    sft_examples: list[dict[str, Any]] = []

    # 3. Direct recall, paraphrased recall, reverse recall
    for did, entity, pairs in structured_records:
        for attr, val in pairs:
            # Direct recall
            q_direct = pick_unique_q([
                f"What is the {attr} of {entity}?",
                f"According to the archive, what is {entity}'s {attr}?",
                f"State the recorded {attr} of {entity}.",
                f"In the archive records, what is the {attr} for {entity}?",
            ])
            if q_direct:
                sft_examples.append({
                    "source_ids": [did],
                    "entity": entity,
                    "entity_type": entity_types.get(entity, "unknown"),
                    "attribute": attr,
                    "question_type": "direct_recall",
                    "question": q_direct,
                    "prompt": OFFICIAL_PROMPT.format(question=q_direct),
                    "completion": val,
                    "verification_status": "verified_from_corpus",
                })

            # Paraphrased recall (50% of facts for diversity)
            if rng.random() < 0.50:
                q_para = pick_unique_q([
                    f"Give the recorded {attr} for {entity}.",
                    f"Which {attr} is recorded for {entity}?",
                    f"Name the {attr} associated with {entity}.",
                    f"Identify the {attr} listed for {entity}.",
                ])
                if q_para:
                    sft_examples.append({
                        "source_ids": [did],
                        "entity": entity,
                        "entity_type": entity_types.get(entity, "unknown"),
                        "attribute": attr,
                        "question_type": "paraphrased_recall",
                        "question": q_para,
                        "prompt": OFFICIAL_PROMPT.format(question=q_para),
                        "completion": val,
                        "verification_status": "verified_from_corpus",
                    })

            # Reverse recall (ONLY globally unique (attr, val) -> entity)
            if len(attr_val_to_entities[(attr, val.lower())]) == 1 and len(val) >= 4:
                q_rev = pick_unique_q([
                    f"Which entry has {val} as its {attr}?",
                    f"Name the entity whose recorded {attr} is {val}.",
                ])
                if q_rev:
                    sft_examples.append({
                        "source_ids": [did],
                        "entity": entity,
                        "entity_type": entity_types.get(entity, "unknown"),
                        "attribute": attr,
                        "question_type": "reverse_recall",
                        "question": q_rev,
                        "prompt": OFFICIAL_PROMPT.format(question=q_rev),
                        "completion": entity,
                        "verification_status": "verified_unique_reverse_in_structured_corpus",
                    })

    # 4. Two-hop reasoning (deterministic verified Sheet1 -> entity2 -> Sheet2 joins)
    two_hop_candidates: list[dict[str, Any]] = []
    for ent1, attrs_map in entity_attr_vals.items():
        for link_attr, vals1 in attrs_map.items():
            if link_attr not in TWO_HOP_LINK_ATTRS or len(vals1) != 1:
                continue
            ent2 = next(iter(vals1))
            if ent2 == ent1 or ent2 not in entity_attr_vals:
                continue
            doc1_ids = entity_attr_doc_ids[(ent1, link_attr)]
            for target_attr, vals2 in entity_attr_vals[ent2].items():
                if target_attr == link_attr or len(vals2) != 1:
                    continue
                final_val = next(iter(vals2))
                if final_val.lower() in {ent1.lower(), ent2.lower()}:
                    continue
                doc2_ids = entity_attr_doc_ids[(ent2, target_attr)]
                q_opts = [
                    f"What is the {target_attr} of the {link_attr} of {ent1}?",
                    f"Find the {link_attr} of {ent1}, then give its {target_attr}.",
                ]
                two_hop_candidates.append({
                    "source_ids": sorted(set(doc1_ids + doc2_ids)),
                    "entity": ent1,
                    "entity_type": entity_types.get(ent1, "unknown"),
                    "intermediate_entity": ent2,
                    "attribute": f"{link_attr} -> {target_attr}",
                    "hops": [
                        {"entity": ent1, "attribute": link_attr, "value": ent2, "source_ids": doc1_ids},
                        {"entity": ent2, "attribute": target_attr, "value": final_val, "source_ids": doc2_ids},
                    ],
                    "q_opts": q_opts,
                    "completion": final_val,
                })

    rng.shuffle(two_hop_candidates)
    two_hop_added = 0
    for cand in two_hop_candidates:
        if two_hop_added >= max_two_hop:
            break
        q_2h = pick_unique_q(cand["q_opts"])
        if not q_2h:
            continue
        sft_examples.append({
            "source_ids": cand["source_ids"],
            "entity": cand["entity"],
            "entity_type": cand["entity_type"],
            "intermediate_entity": cand["intermediate_entity"],
            "attribute": cand["attribute"],
            "hops": cand["hops"],
            "question_type": "two_hop_reasoning",
            "question": q_2h,
            "prompt": OFFICIAL_PROMPT.format(question=q_2h),
            "completion": cand["completion"],
            "verification_status": "verified_two_hop_structured_join",
        })
        two_hop_added += 1

    # 5. False-premise correction (plausible wrong value of the SAME attribute -> exact true_val)
    fp_candidates: list[dict[str, Any]] = []
    for ent, attrs_map in entity_attr_vals.items():
        for attr, true_vals in attrs_map.items():
            if len(true_vals) != 1:
                continue
            pool = attr_value_pool.get(attr, [])
            if len(pool) < 2:
                continue
            true_val = next(iter(true_vals))
            fp_candidates.append((ent, attr, true_val, entity_attr_doc_ids[(ent, attr)]))

    rng.shuffle(fp_candidates)
    fp_added = 0
    for ent, attr, true_val, sids in fp_candidates:
        if fp_added >= max_false_premise:
            break
        # Pick a demonstrably different value of the same attribute
        pool = attr_value_pool[attr]
        false_val = None
        for _ in range(10):
            cand_v = rng.choice(pool)
            if cand_v.lower() != true_val.lower():
                false_val = cand_v
                break
        if not false_val:
            continue
        q_fp = pick_unique_q([
            f"Is {false_val} the {attr} of {ent}? Give the correct value.",
            f"The {attr} of {ent} is {false_val}. Give the corrected value.",
        ])
        if not q_fp:
            continue
        sft_examples.append({
            "source_ids": sorted(set(sids)),
            "entity": ent,
            "entity_type": entity_types.get(ent, "unknown"),
            "attribute": attr,
            "false_premise_value": false_val,
            "true_value": true_val,
            "question_type": "false_premise_correction",
            "question": q_fp,
            "prompt": OFFICIAL_PROMPT.format(question=q_fp),
            "completion": true_val,
            "verification_status": "verified_false_premise_correction",
        })
        fp_added += 1

    # 6. Strictly validated UNKNOWN examples (exact entity-type schema + full-corpus prose check)
    unknown_stats: Counter[str] = Counter()
    rejected_samples: list[dict[str, Any]] = []
    ambiguous_samples: list[dict[str, Any]] = []
    unknown_added = 0

    for ent in sorted(entity_types.keys()):
        et = entity_types[ent]
        allowed = ENTITY_SCHEMAS[et]["allowed"]
        present = entity_attrs[ent]
        missing_attrs = sorted(allowed - present)
        if not missing_attrs:
            continue

        ent_low = ent.lower()
        ent_toks = WORD_RE.findall(ent_low)
        cand_sets = [set(token_to_prose_ids.get(t, [])) for t in ent_toks]
        prose_ids = [
            did for did in (set.intersection(*cand_sets) if cand_sets else set())
            if ent_low in corpus_lower_by_id[did]
        ]

        for attr in missing_attrs:
            unknown_stats["total_candidates_evaluated"] += 1
            if attr in entity_attrs[ent]:
                unknown_stats["rejected_present_in_structured"] += 1
                continue

            cues = PROSE_ATTR_CUES.get(attr, [attr])
            hit_doc = None
            hit_reason = None
            for did in prose_ids:
                p_low = corpus_lower_by_id[did]
                for sent in re.split(r"(?<=[.!?])\s+", p_low):
                    if sentence_subject_matches(sent, ent_low, cues):
                        hit_doc = did
                        hit_reason = "rejected_prose_same_subject_cue"
                        break
                if hit_doc:
                    break

            if hit_doc:
                unknown_stats[hit_reason] += 1
                if len(rejected_samples) < 15:
                    rejected_samples.append({
                        "entity": ent,
                        "entity_type": et,
                        "attribute": attr,
                        "evidence_doc_id": hit_doc,
                        "reason": hit_reason,
                    })
                continue

            q_unk = pick_unique_q([
                f"What is the {attr} of {ent}?",
                f"According to the archive, what is {ent}'s {attr}?",
                f"State the recorded {attr} of {ent}.",
            ])
            if not q_unk:
                unknown_stats["rejected_question_collision_or_dup"] += 1
                continue

            unknown_stats["accepted_verified_unknown"] += 1
            unknown_added += 1
            sft_examples.append({
                "source_ids": sorted(set(entity_doc_ids[ent])),
                "entity": ent,
                "entity_type": et,
                "attribute": attr,
                "question_type": "missing_information",
                "question": q_unk,
                "prompt": OFFICIAL_PROMPT.format(question=q_unk),
                "completion": "UNKNOWN",
                "verification_status": "verified_absent_typed_full_corpus",
                "prose_docs_checked": len(prose_ids),
            })

    rng.shuffle(sft_examples)
    sft_path = out_dir / "sft_verified_qa.jsonl"
    with sft_path.open("w", encoding="utf-8") as f:
        for ex in sft_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    type_counts = dict(Counter(e["question_type"] for e in sft_examples))
    entity_type_counts = dict(Counter(entity_types.values()))

    unknown_audit = {
        "schema_types_defined": len(ENTITY_SCHEMAS),
        "typed_entities": len(entity_types),
        "untyped_entities_skipped": untyped_entities,
        "entity_type_counts": entity_type_counts,
        "counts": dict(unknown_stats),
        "accepted_count": unknown_added,
        "rejected_samples": rejected_samples,
        "ambiguous_samples": ambiguous_samples,
        "policy": (
            "Only attributes in the entity's exact 12-type schema that are absent from ALL "
            "structured sheets for that entity AND absent from subject-aligned prose sentences "
            "across all 90,111 corpus passages are retained as UNKNOWN."
        ),
    }
    unknown_audit_path.parent.mkdir(parents=True, exist_ok=True)
    unknown_audit_path.write_text(json.dumps(unknown_audit, indent=2) + "\n", encoding="utf-8")

    summary = {
        "version": "v2_6_question_types",
        "seed": seed,
        "cpt_file": str(cpt_path),
        "cpt_passages": len(rows),
        "sft_file": str(sft_path),
        "sft_total_examples": len(sft_examples),
        "sft_by_question_type": type_counts,
        "collisions_rephrased": collisions_rephrased,
        "unknown_audit_summary": dict(unknown_stats),
        "entity_type_counts": entity_type_counts,
        "practice_answers_read": False,
    }

    # Write updated report
    total = max(1, len(sft_examples))
    lines = [
        "# Neutron Star — Dataset C Training Representation & Quality Report (v2)",
        "",
        "**Generated (UTC):** `2026-12-27`  ",
        "**Source:** `data/processed/elsewhere_atlas/corpus.parquet` (`90,111` passages, `usage_role='train_corpus'`)  ",
        "**Practice expected/accepted answers read:** **`NO` (question strings used solely as collision blocklist)**  ",
        "**Seed:** `42`",
        "",
        "---",
        "",
        "## 1. Training Artifacts",
        "",
        "| Artifact | Rows | Purpose |",
        "| :--- | ---: | :--- |",
        f"| `data/training/dataset_c/cpt_corpus.jsonl` | `{len(rows):,}` | Raw passages for Experiment B CPT stage |",
        f"| `data/training/dataset_c/sft_verified_qa.jsonl` | `{len(sft_examples):,}` | **Identical** verified SFT set for Exp A & Exp B |",
        f"| `reports/unknown_audit_report.json` | `{unknown_added:,}` accepted | Full rejection/acceptance audit of typed `UNKNOWN` generation |",
        "",
        "---",
        "",
        "## 2. All 6 Official Question Types (Natural Corpus-Supported Counts)",
        "",
        "| Question Type | Count | Share | Verification Method |",
        "| :--- | ---: | ---: | :--- |",
    ]
    for qtype in [
        "direct_recall", "paraphrased_recall", "reverse_recall",
        "two_hop_reasoning", "false_premise_correction", "missing_information",
    ]:
        cnt = type_counts.get(qtype, 0)
        lines.append(f"| `{qtype}` | `{cnt:,}` | `{cnt/total*100:.1f}%` | Verified deterministically from `corpus.parquet` |")

    lines += [
        "",
        f"- **Exact practice-question collisions avoided via rephrasing:** `{collisions_rephrased}` (supporting facts preserved).",
        f"- **Typed entities classified (12-type ontology):** `{len(entity_types):,}` / `{len(entity_attrs):,}` (`{untyped_entities}` untyped skipped for `UNKNOWN`).",
        f"- **UNKNOWN candidates evaluated / accepted / rejected (prose same-subject):** `{unknown_stats['total_candidates_evaluated']:,}` / `{unknown_stats['accepted_verified_unknown']:,}` / `{unknown_stats['rejected_prose_same_subject_cue']:,}`.",
        "",
        "---",
        "",
        "## 3. Entity-Type Distribution (12 Discovered Schemas)",
        "",
        "| Entity Type | Count |",
        "| :--- | ---: |",
    ]
    for et, cnt in sorted(entity_type_counts.items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{et}` | `{cnt:,}` |")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(build_representations(), indent=2))
