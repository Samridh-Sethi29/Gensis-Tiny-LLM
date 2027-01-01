"""Full Fine-Tuning (Adafactor BF16) trainer for Student C overnight experiments.

Updates ALL 361,821,120 parameters (41.7x more trainable capacity than LoRA r=16)
to overcome the low-rank factual memorization bottleneck diagnosed in Phase 1.

Memory profile (verified on RTX 4050 6 GB):
- Peak VRAM: ~4,015 MiB / 6,140 MiB (>2 GiB headroom)
- Process RSS: ~1.29 GiB
- Final deployed model size: exact 361,821,120 parameters (<= 500M cap!)

Saves a full standalone checkpoint (`model.save_pretrained` + tokenizer) at the end
of EVERY epoch so each epoch can be independently evaluated without overwriting.

Usage:
    .train-venv\\Scripts\\python.exe -m scripts.train_full_ft_overnight \
        --exp-name exp_c_full_ft_v3 \
        --train-file data/processed/student_c_overnight/teacher_qa.jsonl \
        --out-dir models/student_c_overnight/full_ft_v3 \
        --epochs 2 --lr 5e-5 --batch-size 16 --grad-accum 1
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
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)
from transformers.optimization import Adafactor

from scripts.train_experiment_a import (
    AssistantOnlySFTDataset,
    DynamicPadCollator,
    append_resource_csv,
)
from scripts.train_experiment_b import save_loss_curve

REPO = "HuggingFaceTB/SmolLM2-360M-Instruct"
REV = "a10cc1512eabd3dde888204e902eca88bddb4951"


class SaveFullModelEachEpoch(TrainerCallback):
    def __init__(self, out_root: Path, tokenizer) -> None:
        self.out_root = out_root
        self.tokenizer = tokenizer
        self.saved_dirs: list[str] = []

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        ep = int(round(state.epoch or 0))
        dest = self.out_root / f"epoch_{ep}"
        dest.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(dest))
        self.tokenizer.save_pretrained(str(dest))
        self.saved_dirs.append(str(dest))
        vm = psutil.virtual_memory()
        vram = torch.cuda.max_memory_allocated() / (1024**2)
        print(
            f"[full_ft] Saved epoch {ep} checkpoint to {dest} | "
            f"peak_vram={vram:.1f} MiB | ram_avail={vm.available/1024**3:.2f} GiB"
        )
        return control


def main() -> None:
    parser = argparse.ArgumentParser(description="Full FT (Adafactor BF16) for Student C.")
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--init-model", default=REPO)
    parser.add_argument("--init-revision", default=REV)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--unknown-upsample", type=int, default=1, help="Repeat UNKNOWN examples Nx inside train set.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Safety guards
    assert "practice" not in str(args.train_file).lower() and "validation" not in str(args.train_file).lower()
    vm_start = psutil.virtual_memory()
    vram_free_mib = torch.cuda.mem_get_info()[0] / (1024**2)
    if vm_start.available / (1024**3) < 1.5:
        raise RuntimeError(f"System RAM too low ({vm_start.available/1024**3:.2f} GiB < 1.5 GiB safety stop)")
    if vram_free_mib < 1024:
        raise RuntimeError(f"Free GPU VRAM too low ({vram_free_mib:.1f} MiB < 1024 MiB safety stop)")

    set_seed(args.seed)
    random.seed(args.seed)

    rows = [json.loads(l) for l in args.train_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.unknown_upsample > 1:
        extra = [r for r in rows if r.get("completion") == "UNKNOWN"] * (args.unknown_upsample - 1)
        rows.extend(extra)
        random.shuffle(rows)
        print(f"[{args.exp_name}] upsampled UNKNOWN x{args.unknown_upsample}: added {len(extra):,} rows -> total {len(rows):,}")

    print(
        f"[{args.exp_name}] loaded {len(rows):,} rows | init={args.init_model} | "
        f"lr={args.lr} | epochs={args.epochs} | bs={args.batch_size}x{args.grad_accum} | "
        f"ram_avail={vm_start.available/1024**3:.2f} GiB | vram_free={vram_free_mib:.1f} MiB"
    )

    rev = args.init_revision if args.init_model == REPO else None
    tok = AutoTokenizer.from_pretrained(args.init_model, revision=rev)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    t_tok = time.perf_counter()
    ds = AssistantOnlySFTDataset(rows, tok, max_seq_len=args.max_seq_len)
    print(
        f"[{args.exp_name}] tokenized in {time.perf_counter()-t_tok:.1f}s | "
        f"non_pad={ds.total_non_pad_tokens:,}/ep | supervised={ds.total_supervised_tokens:,}/ep | "
        f"truncated={ds.truncated_count} | prefix_mismatch={ds.prefix_mismatch_count}"
    )
    assert ds.truncated_count == 0 and ds.prefix_mismatch_count == 0

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = AutoModelForCausalLM.from_pretrained(args.init_model, revision=rev, dtype=torch.bfloat16)
    model.config.use_cache = False
    model.set_use_kernels(False)
    model.set_use_kernels = lambda *a, **k: None
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total_params <= 500_000_000
    print(f"[{args.exp_name}] FULL FT params: total={total_params:,} | trainable={trainable_params:,} (<=500M: True)")

    steps_per_ep = math.ceil(len(ds) / (args.batch_size * args.grad_accum))
    total_steps = steps_per_ep * args.epochs
    warmup = max(1, int(total_steps * 0.03))

    optimizer = Adafactor(
        model.parameters(),
        lr=args.lr,
        relative_step=False,
        scale_parameter=False,
        warmup_init=False,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=total_steps,
        pct_start=max(0.02, warmup / max(1, total_steps)),
        anneal_strategy="cos",
        cycle_momentum=False,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cb = SaveFullModelEachEpoch(args.out_dir, tok)

    t_args = TrainingArguments(
        output_dir=str(args.out_dir / "checkpoints"),
        num_train_epochs=float(args.epochs),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=True,
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=100,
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
        optimizers=(optimizer, scheduler),
        callbacks=[cb],
    )

    t0 = time.perf_counter()
    out = trainer.train()
    elapsed = time.perf_counter() - t0

    loss = float(out.training_loss)
    if not math.isfinite(loss):
        raise RuntimeError(f"Non-finite loss: {loss}")

    peak_vram = torch.cuda.max_memory_allocated() / (1024**2)
    vm_end = psutil.virtual_memory()
    rss = psutil.Process().memory_info().rss / (1024**3)

    summary = {
        "experiment": args.exp_name,
        "method": "full_ft_adafactor_bf16",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "init_model": args.init_model,
        "init_revision": rev,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "train_file": str(args.train_file),
        "num_examples_per_epoch": len(ds),
        "unknown_upsample": args.unknown_upsample,
        "non_pad_tokens_total": ds.total_non_pad_tokens * args.epochs,
        "supervised_tokens_total": ds.total_supervised_tokens * args.epochs,
        "epochs": args.epochs,
        "global_steps": out.global_step,
        "train_loss": round(loss, 6),
        "lr": args.lr,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "peak_vram_mib": round(peak_vram, 2),
        "ram_start_avail_gib": round(vm_start.available / (1024**3), 2),
        "ram_end_avail_gib": round(vm_end.available / (1024**3), 2),
        "process_rss_gib": round(rss, 3),
        "elapsed_sec": round(elapsed, 2),
        "saved_epoch_dirs": cb.saved_dirs,
        "log_history": trainer.state.log_history,
    }
    log_file = Path(f"logs/{args.exp_name}.log")
    log_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_loss_curve(
        trainer.state.log_history,
        Path(f"reports/figures/{args.exp_name}_loss.png"),
        f"{args.exp_name} — Full FT (Adafactor BF16, 361.8M params) Loss Curve",
    )
    append_resource_csv(
        Path("logs/resource_usage.csv"),
        {
            "timestamp_utc": summary["timestamp_utc"],
            "stage": f"Overnight_{args.exp_name}",
            "event_type": "full_ft_adafactor_bf16",
            "dataset_or_model": f"elsewhere_atlas_v3/{args.exp_name}",
            "revision": rev or "local_checkpoint",
            "student_tokens_processed": ds.total_non_pad_tokens * args.epochs,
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
            "notes": f"Full FT 361.8M params; lr={args.lr}; unknown_upsample={args.unknown_upsample}",
        },
    )
    print(
        f"[{args.exp_name}] DONE | loss={loss:.4f} | steps={out.global_step} | "
        f"peak_vram={peak_vram:.1f} MiB | rss={rss:.2f} GiB | elapsed={elapsed:.1f}s"
    )


if __name__ == "__main__":
    main()
