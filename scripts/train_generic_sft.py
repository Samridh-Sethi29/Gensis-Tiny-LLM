"""Independent SFT trainer for Student A (FictionalQA) or Student B (repliqa_0 ONLY).

Always starts from a FRESH untouched base checkpoint — zero cross-student sharing.
Saves only the isolated LoRA adapter and logs exact tokens/VRAM/RAM/loss.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from scripts.train_experiment_a import (
    AssistantOnlySFTDataset,
    DynamicPadCollator,
    append_resource_csv,
)
from scripts.train_experiment_b import save_loss_curve

REPO = "HuggingFaceTB/SmolLM2-360M-Instruct"
REV = "a10cc1512eabd3dde888204e902eca88bddb4951"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--student", choices=["student_a", "student_b"], required=True)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    random.seed(args.seed)

    rows = [json.loads(l) for l in args.train_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[{args.student}] loaded {len(rows):,} rows from {args.train_file}")

    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    ds = AssistantOnlySFTDataset(rows, tok, max_seq_len=args.max_seq_len)
    print(
        f"[{args.student}] non_pad={ds.total_non_pad_tokens:,} | supervised={ds.total_supervised_tokens:,} | "
        f"truncated={ds.truncated_count}"
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    vm_start = psutil.virtual_memory()

    base = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.bfloat16)
    base.config.use_cache = False
    base.set_use_kernels(False)
    base.set_use_kernels = lambda *a, **k: None
    sample_before = base.model.layers[0].self_attn.q_proj.weight.detach().clone().cpu()
    base_params = sum(p.numel() for p in base.parameters())

    peft_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, peft_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    assert total <= 500_000_000

    steps_per_ep = math.ceil(len(ds) / (args.batch_size * args.grad_accum))
    warmup = max(1, int(steps_per_ep * args.epochs * 0.05))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_args = TrainingArguments(
        output_dir=str(args.out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup,
        weight_decay=0.01,
        bf16=True,
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=25,
        save_strategy="no",
        report_to=[],
        seed=args.seed,
        data_seed=args.seed,
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=t_args,
        train_dataset=ds,
        data_collator=DynamicPadCollator(pad_token_id=tok.pad_token_id),
    )

    t0 = time.perf_counter()
    out = trainer.train()
    elapsed = time.perf_counter() - t0

    unchanged = torch.equal(sample_before, model.base_model.model.model.layers[0].self_attn.q_proj.weight.detach().cpu())
    assert unchanged
    loss = float(out.training_loss)
    peak_vram = torch.cuda.max_memory_allocated() / (1024**2)
    vm_end = psutil.virtual_memory()
    rss = psutil.Process().memory_info().rss / (1024**3)

    adapter_dir = args.out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))

    summary = {
        "student": args.student,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_repo_id": REPO,
        "model_revision": REV,
        "base_params": base_params,
        "trainable_lora_params": trainable,
        "total_unmerged_params": total,
        "base_weights_unchanged": unchanged,
        "train_file": str(args.train_file),
        "num_examples": len(ds),
        "non_pad_tokens_per_epoch": ds.total_non_pad_tokens,
        "supervised_tokens_per_epoch": ds.total_supervised_tokens,
        "truncated_count": ds.truncated_count,
        "epochs": args.epochs,
        "global_steps": out.global_step,
        "train_loss": round(loss, 6),
        "peak_vram_mib": round(peak_vram, 2),
        "ram_start_avail_gib": round(vm_start.available / (1024**3), 2),
        "ram_end_avail_gib": round(vm_end.available / (1024**3), 2),
        "process_rss_gib": round(rss, 3),
        "elapsed_sec": round(elapsed, 2),
        "adapter_dir": str(adapter_dir),
        "log_history": trainer.state.log_history,
    }
    Path(f"logs/{args.student}_sft_training.log").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_loss_curve(
        trainer.state.log_history,
        Path(f"reports/figures/{args.student}_sft_loss.png"),
        f"{args.student.upper()} Independent SFT Loss Curve (SmolLM2-360M-Instruct LoRA r=16)",
    )
    append_resource_csv(
        Path("logs/resource_usage.csv"),
        {
            "timestamp_utc": summary["timestamp_utc"],
            "stage": f"Week1_{args.student.upper()}",
            "event_type": "independent_sft_lora",
            "dataset_or_model": f"{args.student}/{REPO}",
            "revision": REV,
            "student_tokens_processed": int(ds.total_non_pad_tokens * args.epochs),
            "teacher_tokens_processed": 0,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "epochs": args.epochs,
            "steps": out.global_step,
            "train_loss": round(loss, 6),
            "peak_vram_mib": round(peak_vram, 2),
            "avail_ram_gib": round(vm_end.available / (1024**3), 2),
            "duration_sec": round(elapsed, 2),
            "status": "completed",
            "notes": f"Independent isolated LoRA r=16 alpha=32 supervised_tokens={ds.total_supervised_tokens}",
        },
    )
    print(f"[{args.student}] DONE | loss={loss:.4f} | steps={out.global_step} | vram={peak_vram:.1f} MiB | elapsed={elapsed:.1f}s")


if __name__ == "__main__":
    main()
