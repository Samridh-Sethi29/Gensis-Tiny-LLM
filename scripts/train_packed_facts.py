"""Stage 1: Sequence-Packed Deep Factual Injection (Full FT Adafactor BF16).

Eliminates the 75%-94% padding & instruction-boilerplate waste of previous runs:
- Reads ONLY `data/processed/elsewhere_atlas/corpus.parquet` (`train_corpus` ONLY)
  and `data/processed/student_c_overnight/structured_facts.jsonl`.
- Packs ALL 9,059 structured fact sheets + clean natural atomic facts + reverse facts
  (and optional full-corpus prose passages) into dense 256-token blocks with 0 padding
  and 100% supervised tokens.
- Uses Full Fine-Tuning (all 361,821,120 params) with Adafactor BF16 at higher LR
  to drive factual cross-entropy loss WAY below the previous 0.74-0.83 plateau.
- Saves standalone checkpoints at intermediate epochs (e.g. half & final).

Usage:
    .train-venv\\Scripts\\python.exe -m scripts.train_packed_facts --epochs 8 --lr 3e-4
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
import pyarrow.parquet as pq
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


def build_packed_blocks(
    tokenizer,
    texts: list[str],
    block_size: int = 256,
    seed: int = 42,
) -> list[list[int]]:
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
            print(f"[packed_facts] Saved epoch {ep} -> {dest} | peak_vram={vram:.1f} MiB | ram_avail={ram:.2f} GiB")
        return control


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Deep packed Full-FT factual injection.")
    parser.add_argument("--exp-name", default="v4_stage1_packed_facts")
    parser.add_argument("--init-model", default=REPO)
    parser.add_argument("--init-revision", default=REV)
    parser.add_argument("--out-dir", type=Path, default=Path("models/student_c_v4_packed/stage1_facts"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--include-prose-ratio", type=float, default=0.0, help="Fraction of prose passages to mix in.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    random.seed(args.seed)

    # 1. Load ONLY train_corpus structured sheets + canonical facts (NEVER practice!)
    corpus_rows = pq.read_table("data/processed/elsewhere_atlas/corpus.parquet").to_pylist()
    assert {r.get("usage_role") for r in corpus_rows} == {"train_corpus"}
    struct_texts = [r["clean_text"] for r in corpus_rows if r["style_bucket"] == "structured_fact_sheet"]

    facts_path = Path("data/processed/student_c_overnight/structured_facts.jsonl")
    fact_rows = [json.loads(l) for l in facts_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Compact forward + reverse atomic facts (100% corpus-verified, ultra high signal density!)
    atomic_texts: list[str] = []
    for fc in fact_rows:
        ent, attr, val = fc["entity"], fc["attribute"], fc["value"]
        atomic_texts.append(f"The {attr} of {ent} is {val}.")
        if fc.get("is_reverse_unique") and len(val) >= 4:
            atomic_texts.append(f"{val} is the {attr} of {ent}.")

    all_texts = list(struct_texts) + atomic_texts
    if args.include_prose_ratio > 0:
        prose_texts = [r["clean_text"] for r in corpus_rows if r["style_bucket"] != "structured_fact_sheet"]
        rng = random.Random(args.seed)
        rng.shuffle(prose_texts)
        k = int(len(prose_texts) * args.include_prose_ratio)
        all_texts.extend(prose_texts[:k])

    print(
        f"[{args.exp_name}] structured_sheets={len(struct_texts):,} | atomic_fwd_rev={len(atomic_texts):,} | "
        f"total_passages={len(all_texts):,}"
    )

    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    t_pack = time.perf_counter()
    blocks = build_packed_blocks(tok, all_texts, block_size=args.block_size, seed=args.seed)
    total_tokens_per_ep = len(blocks) * args.block_size
    print(
        f"[{args.exp_name}] packed into {len(blocks):,} blocks x {args.block_size} tokens = "
        f"{total_tokens_per_ep:,} tokens/ep in {time.perf_counter()-t_pack:.1f}s (0 padding waste!)"
    )

    ds = PackedTokenDataset(blocks)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    vm_start = psutil.virtual_memory()

    rev = args.init_revision if args.init_model == REPO else None
    model = AutoModelForCausalLM.from_pretrained(args.init_model, revision=rev, dtype=torch.bfloat16)
    model.config.use_cache = False
    model.set_use_kernels(False)
    model.set_use_kernels = lambda *a, **k: None
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params <= 500_000_000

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

    save_eps = {max(1, args.epochs // 2), args.epochs}
    cb = SaveAtEpochsCallback(args.out_dir, tok, save_eps)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t_args = TrainingArguments(
        output_dir=str(args.out_dir / "checkpoints"),
        num_train_epochs=float(args.epochs),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=True,
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=50,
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
        f"lr={args.lr} | epochs={args.epochs} | save_eps={sorted(save_eps)}"
    )
    t0 = time.perf_counter()
    out = trainer.train()
    elapsed = time.perf_counter() - t0

    loss = float(out.training_loss)
    peak_vram = torch.cuda.max_memory_allocated() / (1024**2)
    vm_end = psutil.virtual_memory()
    rss = psutil.Process().memory_info().rss / (1024**3)

    summary = {
        "experiment": args.exp_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_params": total_params,
        "num_blocks": len(blocks),
        "block_size": args.block_size,
        "tokens_per_epoch": total_tokens_per_ep,
        "tokens_total": total_tokens_per_ep * args.epochs,
        "epochs": args.epochs,
        "global_steps": out.global_step,
        "train_loss": round(loss, 6),
        "lr": args.lr,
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
        f"{args.exp_name} — Packed Full-FT Factual Injection ({args.epochs} ep, lr={args.lr})",
    )
    append_resource_csv(
        Path("logs/resource_usage.csv"),
        {
            "timestamp_utc": summary["timestamp_utc"],
            "stage": f"V4_{args.exp_name}",
            "event_type": "packed_full_ft_adafactor_bf16",
            "dataset_or_model": f"elsewhere_atlas_v4/{args.exp_name}",
            "revision": REV,
            "student_tokens_processed": total_tokens_per_ep * args.epochs,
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
            "notes": f"Packed {len(blocks)}x{args.block_size} blocks; lr={args.lr}; atomic fwd+rev + structured sheets",
        },
    )
    print(
        f"[{args.exp_name}] DONE | loss={loss:.4f} | steps={out.global_step} | "
        f"peak_vram={peak_vram:.1f} MiB | elapsed={elapsed:.1f}s"
    )


if __name__ == "__main__":
    main()
