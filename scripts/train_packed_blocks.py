"""Generic Stage 1: Sequence-Packed Full Fine-Tuning (Adafactor BF16).

Loads any pre-packed `blocks.jsonl` (`{"input_ids": [...]}` rows, 0 padding waste,
100% supervised tokens) and runs Full Fine-Tuning on the approved student base
checkpoint (`SmolLM2-360M-Instruct`, 361,821,120 params <= 500M cap).

Works independently for Student A (FictionalQA) and Student B (repliqa_0).

Usage:
    .train-venv\\Scripts\\python.exe -m scripts.train_packed_blocks \
        --exp-name student_a_stage1_packed \
        --dataset-label fictionalqa_v5 \
        --blocks-file data/processed/student_a/packed_facts/blocks.jsonl \
        --out-dir models/student_a_v5/stage1_packed \
        --epochs 8 --lr 3e-4 --batch-size 8 --grad-accum 2 --save-epochs 4,8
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
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)
from transformers.optimization import Adafactor

from scripts.train_experiment_a import append_resource_csv
from scripts.train_experiment_b import save_loss_curve

REPO = "HuggingFaceTB/SmolLM2-360M-Instruct"
REV = "a10cc1512eabd3dde888204e902eca88bddb4951"


class PackedTokenDataset(Dataset):
    """Fixed-length dense packed Causal LM blocks (0 padding waste, 100% supervised)."""

    def __init__(self, blocks: list[list[int]]) -> None:
        self.blocks = blocks

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ids = torch.tensor(self.blocks[idx], dtype=torch.long)
        return {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "labels": ids.clone(),
        }


class SaveAtEpochsCallback(TrainerCallback):
    def __init__(self, out_root: Path, tokenizer, save_epochs: set[int]) -> None:
        self.out_root = out_root
        self.tokenizer = tokenizer
        self.save_epochs = save_epochs
        self.saved: list[str] = []

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        ep = int(round(state.epoch or 0))
        if ep in self.save_epochs:
            dest = self.out_root / f"epoch_{ep}"
            dest.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(dest))
            self.tokenizer.save_pretrained(str(dest))
            self.saved.append(str(dest))
            vram = torch.cuda.max_memory_allocated() / (1024**2)
            ram = psutil.virtual_memory().available / (1024**3)
            print(f"[packed_blocks] Saved epoch {ep} -> {dest} | peak_vram={vram:.1f} MiB | ram_avail={ram:.2f} GiB")
        return control


def main() -> None:
    parser = argparse.ArgumentParser(description="Generic Stage 1 packed Full-FT Adafactor BF16 trainer.")
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--dataset-label", required=True)
    parser.add_argument("--blocks-file", type=Path, required=True)
    parser.add_argument("--init-model", default=REPO)
    parser.add_argument("--init-revision", default=REV)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--save-epochs", default="", help="Comma-separated epoch numbers to save; default half & final.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Safety guards
    assert "validation" not in str(args.blocks_file).lower() and "practice" not in str(args.blocks_file).lower()
    vm_start = psutil.virtual_memory()
    vram_free_mib = torch.cuda.mem_get_info()[0] / (1024**2)
    if vm_start.available / (1024**3) < 1.5:
        raise RuntimeError(f"System RAM too low ({vm_start.available/1024**3:.2f} GiB < 1.5 GiB safety stop)")
    if vram_free_mib < 1024:
        raise RuntimeError(f"Free GPU VRAM too low ({vram_free_mib:.1f} MiB < 1024 MiB safety stop)")

    set_seed(args.seed)
    random.seed(args.seed)

    blocks: list[list[int]] = []
    with args.blocks_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                blocks.append(json.loads(line)["input_ids"])
    assert len(blocks) > 0, f"No blocks loaded from {args.blocks_file}"
    block_size = len(blocks[0])
    tokens_per_ep = sum(len(b) for b in blocks)
    print(
        f"[{args.exp_name}] loaded {len(blocks):,} blocks (len={block_size}) = "
        f"{tokens_per_ep:,} tokens/ep from {args.blocks_file}"
    )

    rev = args.init_revision if args.init_model == REPO else None
    tok = AutoTokenizer.from_pretrained(args.init_model, revision=rev)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    ds = PackedTokenDataset(blocks)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = AutoModelForCausalLM.from_pretrained(args.init_model, revision=rev, dtype=torch.bfloat16)
    model.config.use_cache = False
    model.set_use_kernels(False)
    model.set_use_kernels = lambda *a, **k: None
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params <= 500_000_000, f"Param cap exceeded: {total_params}"

    steps_per_ep = math.ceil(len(ds) / (args.batch_size * args.grad_accum))
    total_steps = steps_per_ep * args.epochs
    warmup = max(1, int(total_steps * 0.04))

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
        pct_start=max(0.03, warmup / max(1, total_steps)),
        anneal_strategy="cos",
        cycle_momentum=False,
    )

    if args.save_epochs.strip():
        save_eps = {int(x.strip()) for x in args.save_epochs.split(",") if x.strip()}
    else:
        save_eps = {max(1, args.epochs // 2), args.epochs}
    cb = SaveAtEpochsCallback(args.out_dir, tok, save_eps)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    logging_steps = max(10, min(50, total_steps // 20))
    t_args = TrainingArguments(
        output_dir=str(args.out_dir / "checkpoints"),
        num_train_epochs=float(args.epochs),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=True,
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=logging_steps,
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
        optimizers=(optimizer, scheduler),
        callbacks=[cb],
    )

    print(
        f"[{args.exp_name}] START | steps={total_steps:,} ({steps_per_ep}/ep) | "
        f"lr={args.lr} | epochs={args.epochs} | save_eps={sorted(save_eps)} | "
        f"ram_avail={vm_start.available/1024**3:.2f} GiB | vram_free={vram_free_mib:.1f} MiB"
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
        "dataset_label": args.dataset_label,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "init_model": args.init_model,
        "init_revision": rev,
        "total_params": total_params,
        "num_blocks": len(blocks),
        "block_size": block_size,
        "tokens_per_epoch": tokens_per_ep,
        "tokens_total": tokens_per_ep * args.epochs,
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
        "saved_dirs": cb.saved,
        "log_history": trainer.state.log_history,
    }
    Path(f"logs/{args.exp_name}.log").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_loss_curve(
        trainer.state.log_history,
        Path(f"reports/figures/{args.exp_name}_loss.png"),
        f"{args.exp_name} — Packed Full-FT ({args.epochs} ep, lr={args.lr})",
    )
    append_resource_csv(
        Path("logs/resource_usage.csv"),
        {
            "timestamp_utc": summary["timestamp_utc"],
            "stage": f"AB_V5_{args.exp_name}",
            "event_type": "packed_full_ft_adafactor_bf16",
            "dataset_or_model": f"{args.dataset_label}/{args.exp_name}",
            "revision": rev or "local_checkpoint",
            "student_tokens_processed": tokens_per_ep * args.epochs,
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
            "notes": f"Packed {len(blocks)}x{block_size} blocks; lr={args.lr}; saved={sorted(save_eps)}",
        },
    )
    print(
        f"[{args.exp_name}] DONE | loss={loss:.4f} | steps={out.global_step} | "
        f"peak_vram={peak_vram:.1f} MiB | rss={rss:.2f} GiB | elapsed={elapsed:.1f}s"
    )


if __name__ == "__main__":
    main()
