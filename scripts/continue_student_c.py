"""Continue training Student C from `exp_b_cpt_then_sft/adapter` for additional SFT epochs.

Saves an independent adapter snapshot after EACH epoch (`ep_plus_1`, `ep_plus_2`, ...)
so we can evaluate every epoch on the 500 official `practice` questions and verify
whether additional epochs improve accuracy/raw score or begin to overfit.

Usage:
    .train-venv\\Scripts\\python.exe -m scripts.continue_student_c --extra-epochs 2 --lr 1e-4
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
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from scripts.train_experiment_a import (
    AssistantOnlySFTDataset,
    DynamicPadCollator,
    append_resource_csv,
)
from scripts.train_experiment_b import save_loss_curve

REPO = "HuggingFaceTB/SmolLM2-360M-Instruct"
REV = "a10cc1512eabd3dde888204e902eca88bddb4951"


class SaveAdapterEachEpochCallback(TrainerCallback):
    """Save clean unmerged LoRA adapter directory at the end of each epoch."""

    def __init__(self, out_root: Path, tokenizer) -> None:
        self.out_root = out_root
        self.tokenizer = tokenizer
        self.saved_dirs: list[str] = []

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        ep_idx = int(round(state.epoch or 0))
        dest = self.out_root / f"epoch_plus_{ep_idx}" / "adapter"
        dest.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(dest))
        self.tokenizer.save_pretrained(str(dest))
        self.saved_dirs.append(str(dest))
        print(f"[continue_c] Saved epoch +{ep_idx} adapter to {dest}")
        return control


def main() -> None:
    parser = argparse.ArgumentParser(description="Continue Student C SFT for additional epochs.")
    parser.add_argument(
        "--init-adapter",
        type=Path,
        default=Path("models/student_c/exp_b_cpt_then_sft/adapter"),
    )
    parser.add_argument(
        "--train-file",
        type=Path,
        default=Path("data/training/dataset_c/sft_verified_qa.jsonl"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("models/student_c/exp_b_continued"),
    )
    parser.add_argument("--extra-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()

    assert "practice" not in str(args.train_file).lower() and "validation" not in str(args.train_file).lower()
    if not args.init_adapter.exists():
        raise FileNotFoundError(f"Initial adapter not found: {args.init_adapter}")

    set_seed(args.seed)
    random.seed(args.seed)

    rows = [json.loads(l) for l in args.train_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[continue_c] loaded {len(rows):,} SFT rows from {args.train_file}")

    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    t_tok0 = time.perf_counter()
    ds = AssistantOnlySFTDataset(rows, tok, max_seq_len=args.max_seq_len)
    print(
        f"[continue_c] tokenized in {time.perf_counter()-t_tok0:.1f}s | "
        f"non_pad_tokens={ds.total_non_pad_tokens:,}/ep | "
        f"supervised={ds.total_supervised_tokens:,}/ep | truncated={ds.truncated_count}"
    )
    assert ds.truncated_count == 0 and ds.prefix_mismatch_count == 0

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    vm_start = psutil.virtual_memory()

    base = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.bfloat16)
    base.config.use_cache = False
    base.set_use_kernels(False)
    base.set_use_kernels = lambda *a, **k: None
    sample_before = base.model.layers[0].self_attn.q_proj.weight.detach().clone().cpu()

    model = PeftModel.from_pretrained(base, str(args.init_adapter), is_trainable=True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    assert total <= 500_000_000
    print(
        f"[continue_c] loaded adapter={args.init_adapter} | trainable={trainable:,} | "
        f"total_unmerged={total:,} (<=500M: True) | extra_epochs={args.extra_epochs} | lr={args.lr}"
    )

    steps_per_ep = math.ceil(len(ds) / (args.batch_size * args.grad_accum))
    warmup = max(1, int(steps_per_ep * args.extra_epochs * 0.03))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cb = SaveAdapterEachEpochCallback(args.out_dir, tok)
    t_args = TrainingArguments(
        output_dir=str(args.out_dir / "checkpoints"),
        num_train_epochs=float(args.extra_epochs),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup,
        weight_decay=0.01,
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
        data_collator=DynamicPadCollator(pad_token_id=tok.pad_token_id),
        callbacks=[cb],
    )

    t0 = time.perf_counter()
    out = trainer.train()
    elapsed = time.perf_counter() - t0

    unchanged = torch.equal(
        sample_before,
        model.base_model.model.model.layers[0].self_attn.q_proj.weight.detach().cpu(),
    )
    assert unchanged, "Base weights were modified!"

    loss = float(out.training_loss)
    peak_vram = torch.cuda.max_memory_allocated() / (1024**2)
    vm_end = psutil.virtual_memory()
    rss = psutil.Process().memory_info().rss / (1024**3)

    summary = {
        "experiment": "exp_b_continued_sft",
        "init_adapter": str(args.init_adapter),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_repo_id": REPO,
        "model_revision": REV,
        "trainable_lora_params": trainable,
        "total_unmerged_params": total,
        "base_weights_unchanged": unchanged,
        "extra_epochs": args.extra_epochs,
        "global_steps": out.global_step,
        "non_pad_tokens_total": ds.total_non_pad_tokens * args.extra_epochs,
        "supervised_tokens_total": ds.total_supervised_tokens * args.extra_epochs,
        "train_loss": round(loss, 6),
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "peak_vram_mib": round(peak_vram, 2),
        "ram_start_avail_gib": round(vm_start.available / (1024**3), 2),
        "ram_end_avail_gib": round(vm_end.available / (1024**3), 2),
        "process_rss_gib": round(rss, 3),
        "elapsed_sec": round(elapsed, 2),
        "saved_epoch_adapters": cb.saved_dirs,
        "log_history": trainer.state.log_history,
    }
    Path("logs/experiment_b_continued_sft.log").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    save_loss_curve(
        trainer.state.log_history,
        Path("reports/figures/exp_b_continued_sft_loss.png"),
        "Experiment B Continued SFT (+2 Epochs) Loss Curve — SmolLM2-360M-Instruct",
    )
    append_resource_csv(
        Path("logs/resource_usage.csv"),
        {
            "timestamp_utc": summary["timestamp_utc"],
            "stage": "Week2_ExpB_CONT_SFT",
            "event_type": "continued_sft_lora",
            "dataset_or_model": f"elsewhere_atlas_v2/{REPO}",
            "revision": REV,
            "student_tokens_processed": ds.total_non_pad_tokens * args.extra_epochs,
            "teacher_tokens_processed": 0,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "epochs": args.extra_epochs,
            "steps": out.global_step,
            "train_loss": round(loss, 6),
            "peak_vram_mib": round(peak_vram, 2),
            "avail_ram_gib": round(vm_end.available / (1024**3), 2),
            "duration_sec": round(elapsed, 2),
            "status": "completed",
            "notes": f"Continued from {args.init_adapter}; saved per-epoch adapters; lr={args.lr}",
        },
    )
    print(
        f"[continue_c] DONE | loss={loss:.4f} | steps={out.global_step} | "
        f"peak_vram={peak_vram:.1f} MiB | rss={rss:.2f} GiB | elapsed={elapsed:.1f}s"
    )


if __name__ == "__main__":
    main()
