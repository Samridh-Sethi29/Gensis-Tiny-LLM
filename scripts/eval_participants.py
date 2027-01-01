"""Official closed-book evaluator using `participants/score.py` (unmodified).

Sends STRICTLY the question text (wrapped in official PROMPT + ChatML) to the model.
Never exposes expected_answer, accepted_answers, question_id, or source documents.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

OFFICIAL_PROMPT = (
    "Use only learned knowledge. Answer concisely. Give all requested names separated "
    "by semicolons. Correct false claims with the recorded value. If unsure or the "
    "information is missing, reply UNKNOWN.\nQuestion: {question}\nAnswer:"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--scorer", type=Path, default=Path(r"C:\Users\shiva\Tiny llm\participants\score.py"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--max-context", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    import psutil
    import pyarrow.parquet as pq
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(args.threads)
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32

    rows = pq.read_table(args.validation, columns=["question_id", "question"]).to_pylist()
    if args.limit:
        rows = rows[: args.limit]

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=dtype).to(args.device)
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with args.out.open("w", encoding="utf-8") as fout:
        for r in tqdm(rows, desc=f"Eval {args.validation.parent.name}"):
            prompt_body = OFFICIAL_PROMPT.format(question=r["question"].strip())
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": prompt_body}],
                tokenize=False,
                add_generation_prompt=True,
            )
            inp = tok(prompt, return_tensors="pt", truncation=True, max_length=args.max_context).to(args.device)
            plen = inp["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(
                    **inp,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            raw = tok.decode(out[0][plen:], skip_special_tokens=True).strip()
            pred = raw.splitlines()[0].strip() if raw else ""
            fout.write(json.dumps({"question_id": r["question_id"], "prediction": pred}, ensure_ascii=False) + "\n")
    elapsed = time.perf_counter() - t0

    res = subprocess.run(
        [sys.executable, str(args.scorer), str(args.validation), str(args.out)],
        capture_output=True,
        text=True,
        check=True,
    )
    score = json.loads(res.stdout)
    n = len(rows)
    counts = score["counts"]
    score["accuracy"] = counts.get("correct", 0) / max(1, n)
    score["n"] = n
    score["meta"] = {
        "model": args.model,
        "revision": args.revision,
        "total_params": total_params,
        "device": args.device,
        "threads": args.threads,
        "max_new_tokens": args.max_new_tokens,
        "elapsed_sec": round(elapsed, 2),
        "mean_latency_sec": round(elapsed / max(1, n), 4),
        "peak_rss_gib": round(psutil.Process().memory_info().rss / 1024**3, 3),
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(score, indent=2) + "\n", encoding="utf-8")
    print(
        f"[eval_participants] {args.validation.parent.name} | n={n} | "
        f"acc={score['accuracy']*100:.2f}% | counts={counts} | marks={score['knowledge_marks']:.2f}/20 | "
        f"{elapsed:.1f}s ({score['meta']['mean_latency_sec']}s/q)"
    )


if __name__ == "__main__":
    main()
