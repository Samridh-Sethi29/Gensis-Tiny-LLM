"""Reusable SFT / LoRA pilot training script with built-in token accounting.

Counts ALL non-padding student tokens (prompts + targets) across epochs and logs
every attempt — including failed runs — to logs/resource_log.csv.

ALWAYS run with --dry-run first to inspect exact token usage before training!
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

TOKEN_BUDGETS = {"A": 10_000_000, "B": 15_000_000, "C": 35_000_000}
LOG_FIELDS = [
    "run_id",
    "date",
    "owner",
    "corpus",
    "model_id",
    "model_revision",
    "stage",
    "student_tokens",
    "teacher_input_tokens",
    "teacher_output_tokens",
    "hardware",
    "elapsed_sec",
    "seed",
    "command",
    "outcome",
    "notes",
]


def append_resource_log(log_path: Path, row: dict) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    exists = log_path.exists() and log_path.stat().st_size > 0
    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in LOG_FIELDS})


def format_example(row: dict) -> str:
    if "text" in row and row["text"]:
        return str(row["text"])
    if "question" in row and ("answer" in row or "expected_answer" in row):
        ans = row.get("answer", row.get("expected_answer", ""))
        return f"Question: {row['question'].strip()}\nAnswer: {str(ans).strip()}"
    if "prompt" in row and "completion" in row:
        return f"{row['prompt']}{row['completion']}"
    raise ValueError(f"Unsupported training example keys: {list(row.keys())}")


def main() -> None:
    parser = argparse.ArgumentParser(description="SFT/LoRA pilot trainer with token accounting.")
    parser.add_argument("--model", required=True, help="Approved HF model ID or local path.")
    parser.add_argument("--revision", default=None, help="Approved exact commit SHA.")
    parser.add_argument("--train-file", type=Path, required=True, help="Training JSONL (official data only).")
    parser.add_argument("--corpus", choices=["A", "B", "C"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--method", choices=["lora", "full"], default="lora")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--owner", default=os.environ.get("USERNAME") or os.environ.get("USER") or "unknown")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--log-csv", type=Path, default=Path("logs/resource_log.csv"))
    parser.add_argument("--dry-run", action="store_true", help="Count tokens only; do not train.")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    run_id = args.run_id or f"{args.corpus}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    cmd_str = " ".join(sys.argv)
    start_time = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_rows = [json.loads(ln) for ln in args.train_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    texts = [format_example(r) for r in raw_rows]

    tokenized = [
        tokenizer(
            t + (tokenizer.eos_token or ""),
            truncation=True,
            max_length=args.max_seq_len,
            padding=False,
        )
        for t in texts
    ]
    tokens_per_epoch = sum(len(x["input_ids"]) for x in tokenized)
    planned_total_tokens = tokens_per_epoch * args.epochs
    budget = TOKEN_BUDGETS[args.corpus]

    print(f"=== SFT Plan ({run_id}) ===")
    print(f"corpus               : {args.corpus} (whole-event budget: {budget:,} tokens)")
    print(f"examples             : {len(tokenized)}")
    print(f"tokens / epoch       : {tokens_per_epoch:,}")
    print(f"epochs               : {args.epochs}")
    print(f"planned student toks : {planned_total_tokens:,} ({planned_total_tokens / budget * 100:.2f}% of budget)")
    print(f"model / revision     : {args.model} @ {args.revision or 'UNPINNED (obtain approval!)'}")

    if args.dry_run:
        print("\nDRY RUN complete — no training executed, 0 tokens consumed.")
        return

    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForCausalLM,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    hw = (
        f"GPU:{torch.cuda.get_device_name(0)}"
        if torch.cuda.is_available()
        else f"CPU:{platform.processor() or os.cpu_count()}c"
    )

    class NonPaddingTokenCounter(TrainerCallback):
        def __init__(self) -> None:
            self.total_tokens = 0

        def on_step_end(self, args_t, state, control, **kwargs):
            # Conservative exact count across steps is computed from attention_mask below
            return control

    outcome = "FAILED"
    processed_tokens = 0
    notes = ""
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision)
        if args.method == "lora":
            from peft import LoraConfig, get_peft_model

            lora_cfg = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_cfg)
            model.print_trainable_parameters()

        ds = Dataset.from_list(tokenized)
        collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

        class CountingCollator:
            def __init__(self, inner):
                self.inner = inner
                self.non_pad_tokens = 0

            def __call__(self, features):
                batch = self.inner(features)
                if "attention_mask" in batch:
                    self.non_pad_tokens += int(batch["attention_mask"].sum().item())
                else:
                    self.non_pad_tokens += int((batch["input_ids"] != tokenizer.pad_token_id).sum().item())
                return batch

        counting_collator = CountingCollator(collator)
        args.output_dir.mkdir(parents=True, exist_ok=True)

        train_args = TrainingArguments(
            output_dir=str(args.output_dir),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            logging_steps=10,
            save_strategy="epoch",
            report_to="none",
            seed=args.seed,
            fp16=torch.cuda.is_available(),
            remove_unused_columns=False,
        )

        trainer = Trainer(
            model=model,
            args=train_args,
            train_dataset=ds,
            data_collator=counting_collator,
            callbacks=[NonPaddingTokenCounter()],
        )

        try:
            train_result = trainer.train()
            processed_tokens = counting_collator.non_pad_tokens
            trainer.save_model(str(args.output_dir / "final"))
            tokenizer.save_pretrained(str(args.output_dir / "final"))
            outcome = "SUCCESS"
            notes = f"method={args.method}, train_loss={train_result.training_loss:.4f}"
        except BaseException:
            processed_tokens = counting_collator.non_pad_tokens
            raise
    except BaseException as exc:
        notes = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        elapsed = round(time.perf_counter() - start_time, 2)
        append_resource_log(
            args.log_csv,
            {
                "run_id": run_id,
                "date": datetime.now(timezone.utc).isoformat(),
                "owner": args.owner,
                "corpus": args.corpus,
                "model_id": args.model,
                "model_revision": args.revision or "UNPINNED",
                "stage": f"pilot_sft_{args.method}",
                "student_tokens": processed_tokens,
                "teacher_input_tokens": 0,
                "teacher_output_tokens": 0,
                "hardware": hw,
                "elapsed_sec": elapsed,
                "seed": args.seed,
                "command": cmd_str,
                "outcome": outcome,
                "notes": notes,
            },
        )
        print(f"\nLogged run {run_id} ({outcome}, {processed_tokens:,} student tokens) to {args.log_csv}")


if __name__ == "__main__":
    main()
