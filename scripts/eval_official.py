"""Official closed-book evaluation & baseline inference script (Neutron Star Week 2).

Uses the exact prompt template and scoring logic from The Elsewhere Atlas `score.py`:
- One question at a time, NO conversation history, NO retrieval/documents.
- Greedy decoding (`do_sample=False`), max 64 generated tokens, 1,024-token context cap.
- Supports CPU-only 4-thread mode (official ranked deployment setting) and CUDA mode.
- Records predictions JSONL (`question_id`, `prediction`, latency) and runs official `score.py`.

Usage:
    python scripts/eval_official.py \
        --model HuggingFaceTB/SmolLM2-360M-Instruct \
        --revision a10cc1512eabd3dde888204e902eca88bddb4951 \
        --questions data/raw/elsewhere_atlas/data/validation.parquet \
        --scorer data/raw/elsewhere_atlas/score.py \
        --out results/student_c/baseline_preds.jsonl \
        --device cpu --threads 4 --max-new-tokens 64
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


def load_questions(path: Path) -> list[dict]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        rows = pq.read_table(path).to_pylist()
    else:
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    return [
        {
            "question_id": r["question_id"],
            "question": r["question"],
        }
        for r in rows
    ]


def extract_concise_answer(raw_text: str) -> str:
    text = raw_text.strip()
    if not text:
        return ""
    return text.splitlines()[0].strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Official closed-book evaluation (Week 2).")
    parser.add_argument("--model", required=True, help="HF repo ID or local checkpoint directory.")
    parser.add_argument("--revision", default=None, help="Pinned model commit SHA.")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter directory.")
    parser.add_argument("--questions", type=Path, required=True, help="Parquet or JSONL eval questions.")
    parser.add_argument("--scorer", type=Path, default=None, help="Optional path to official score.py.")
    parser.add_argument("--out", type=Path, required=True, help="Output predictions JSONL path.")
    parser.add_argument("--summary-out", type=Path, default=None, help="Optional score summary JSON path.")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads (official spec: 4).")
    parser.add_argument("--max-context", type=int, default=1024, help="Max input context tokens.")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Max generated tokens.")
    parser.add_argument("--use-chat-template", action="store_true", help="Wrap prompt using tokenizer chat template.")
    parser.add_argument("--limit", type=int, default=None, help="Optional question cap for smoke tests.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import psutil
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)

    device = "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    avail_ram_gib = psutil.virtual_memory().available / (1024**3)
    print(f"[eval_official] device={device} dtype={dtype} threads={args.threads} avail_ram={avail_ram_gib:.2f} GiB")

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

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[eval_official] loaded model total_params={total_params:,} (<=500M: {total_params <= 500_000_000})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    latencies: list[float] = []
    t_start = time.perf_counter()

    with args.out.open("w", encoding="utf-8") as fout:
        for item in tqdm(questions, desc="Closed-book eval"):
            prompt_body = OFFICIAL_PROMPT.format(question=item["question"].strip())
            if args.use_chat_template and getattr(tokenizer, "chat_template", None):
                prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt_body}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                prompt = prompt_body

            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=args.max_context,
            ).to(device)
            prompt_len = inputs["input_ids"].shape[1]

            t0 = time.perf_counter()
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            dt = time.perf_counter() - t0
            latencies.append(dt)

            raw_gen = tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True)
            pred = extract_concise_answer(raw_gen)

            fout.write(
                json.dumps(
                    {
                        "question_id": item["question_id"],
                        "prediction": pred,
                        "prediction_raw": raw_gen,
                        "latency_sec": round(dt, 4),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    elapsed = time.perf_counter() - t_start
    mean_lat = sum(latencies) / len(latencies) if latencies else 0.0
    print(f"[eval_official] wrote {len(questions)} predictions to {args.out} in {elapsed:.1f}s (mean {mean_lat:.2f}s/q)")

    if args.scorer and args.scorer.exists() and args.questions.suffix == ".parquet":
        res = subprocess.run(
            [sys.executable, str(args.scorer), str(args.questions), str(args.out)],
            capture_output=True,
            text=True,
            check=True,
        )
        score_obj = json.loads(res.stdout)
        score_obj["meta"] = {
            "model": args.model,
            "revision": args.revision,
            "adapter": args.adapter,
            "total_params": total_params,
            "device": device,
            "threads": args.threads,
            "use_chat_template": args.use_chat_template,
            "max_new_tokens": args.max_new_tokens,
            "elapsed_sec": round(elapsed, 2),
            "mean_latency_sec": round(mean_lat, 4),
            "peak_rss_gib": round(psutil.Process().memory_info().rss / (1024**3), 3),
        }
        summary_path = args.summary_out or args.out.with_suffix(".score.json")
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(score_obj, indent=2) + "\n", encoding="utf-8")
        print(
            f"[eval_official] score: acc={score_obj['accuracy']*100:.2f}% | "
            f"outcomes={score_obj['outcomes']} | marks={score_obj['knowledge_marks']:.2f}/20"
        )
        print(f"[eval_official] saved summary to {summary_path}")


if __name__ == "__main__":
    main()
