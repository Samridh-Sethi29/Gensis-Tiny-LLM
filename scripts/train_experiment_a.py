"""Experiment A: Direct SFT with LoRA on Dataset C v2 (The Elsewhere Atlas).

Strictly implements `configs/exp_c_direct_sft.yaml`:
- Base checkpoint: HuggingFaceTB/SmolLM2-360M-Instruct (rev a10cc1512eabd3dde888204e902eca88bddb4951)
- Dataset: data/training/dataset_c/sft_verified_qa.jsonl (63,902 verified examples; NEVER touches practice)
- Exact ChatML formatting + verified assistant-only loss masking (-100 on prompt tokens)
- Standard LoRA (r=16, alpha=32, dropout=0.05, all 7 linear projections)
- Saves ONLY the LoRA adapter independently (never overwrites base checkpoint, never merges)
- Records exact token counts, trainable/total params, VRAM, RAM, loss history, and loss curve PNG

Usage:
    # Smoke test (10 optimizer steps)
    .train-venv\\Scripts\\python.exe scripts/train_experiment_a.py --smoke-steps 10

    # Full 1-epoch Experiment A run
    .train-venv\\Scripts\\python.exe scripts/train_experiment_a.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
import torch
import yaml
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)


class AssistantOnlySFTDataset(Dataset):
    """Pre-tokenized ChatML SFT dataset with exact assistant-only loss masking."""

    def __init__(self, rows: list[dict[str, Any]], tokenizer, max_seq_len: int = 256) -> None:
        self.samples: list[dict[str, list[int]]] = []
        self.total_non_pad_tokens = 0
        self.total_supervised_tokens = 0
        self.total_masked_tokens = 0
        self.truncated_count = 0
        self.prefix_mismatch_count = 0

        for r in rows:
            p_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": r["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            f_text = tokenizer.apply_chat_template(
                [
                    {"role": "user", "content": r["prompt"]},
                    {"role": "assistant", "content": r["completion"]},
                ],
                tokenize=False,
                add_generation_prompt=False,
            )
            p_ids = tokenizer.encode(p_text, add_special_tokens=False)
            f_ids = tokenizer.encode(f_text, add_special_tokens=False)

            if f_ids[: len(p_ids)] != p_ids:
                self.prefix_mismatch_count += 1

            if len(f_ids) > max_seq_len:
                self.truncated_count += 1
                f_ids = f_ids[:max_seq_len]

            mask_len = min(len(p_ids), len(f_ids))
            labels = [-100] * mask_len + f_ids[mask_len:]
            attn = [1] * len(f_ids)

            self.total_non_pad_tokens += len(f_ids)
            self.total_masked_tokens += mask_len
            self.total_supervised_tokens += len(f_ids) - mask_len
            self.samples.append(
                {
                    "input_ids": f_ids,
                    "attention_mask": attn,
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


class DynamicPadCollator:
    """Pads input_ids, attention_mask, and labels (-100) dynamically per batch."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_ids = []
        batch_attn = []
        batch_labels = []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            batch_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
            batch_attn.append(f["attention_mask"] + [0] * pad_n)
            batch_labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attn, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def save_loss_curve(log_history: list[dict[str, Any]], out_png: Path) -> None:
    steps = [h["step"] for h in log_history if "loss" in h]
    losses = [h["loss"] for h in log_history if "loss" in h]
    if not steps:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4.5))
    plt.plot(steps, losses, linewidth=1.6, label="Train Loss (assistant-only)")
    plt.xlabel("Optimizer Step")
    plt.ylabel("Loss")
    plt.title("Experiment A — Direct SFT Loss Curve (SmolLM2-360M-Instruct LoRA r=16)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def append_resource_csv(csv_path: Path, row: dict[str, Any]) -> None:
    header = [
        "timestamp_utc", "stage", "event_type", "dataset_or_model", "revision",
        "student_tokens_processed", "teacher_tokens_processed", "batch_size",
        "grad_accum", "epochs", "steps", "train_loss", "peak_vram_mib",
        "avail_ram_gib", "duration_sec", "status", "notes",
    ]
    write_header = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        if write_header:
            w.writeheader()
        w.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment A: Direct SFT (LoRA BF16).")
    parser.add_argument("--config", type=Path, default=Path("configs/exp_c_direct_sft.yaml"))
    parser.add_argument("--smoke-steps", type=int, default=0, help="If >0, run a short smoke test only.")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional override for per_device_train_batch_size.")
    parser.add_argument("--grad-accum", type=int, default=None, help="Optional override for gradient_accumulation_steps.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    sft_cfg = cfg["stages"]["sft"]
    lora_cfg = cfg["lora"]
    model_cfg = cfg["model"]
    seed = int(cfg["experiment"]["seed"])
    set_seed(seed)
    random.seed(seed)

    batch_size = int(args.batch_size or sft_cfg["per_device_train_batch_size"])
    grad_accum = int(args.grad_accum or sft_cfg["gradient_accumulation_steps"])
    max_seq_len = int(sft_cfg["max_seq_len"])
    epochs = float(sft_cfg["num_train_epochs"])
    lr = float(sft_cfg["learning_rate"])

    repo_id = model_cfg["repo_id"]
    revision = model_cfg["revision"]
    is_smoke = args.smoke_steps > 0
    out_dir = Path("models/student_c/exp_a_smoke") if is_smoke else Path(sft_cfg["output_dir"])
    log_path = Path("logs/experiment_a_smoke.json") if is_smoke else Path("logs/experiment_a_training.log")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Pre-flight check
    vm_start = psutil.virtual_memory()
    print(f"[exp_a] mode={'SMOKE' if is_smoke else 'FULL'} | avail_ram={vm_start.available/1024**3:.2f} GiB | cuda={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Experiment A training.")

    # 2. Load data (strictly sft_verified_qa.jsonl — NEVER practice)
    train_file = Path(sft_cfg["train_file"])
    assert "practice" not in str(train_file).lower() and "validation" not in str(train_file).lower()
    rows = [json.loads(line) for line in train_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if is_smoke:
        rows = rows[: max(64, args.smoke_steps * batch_size * grad_accum)]
    print(f"[exp_a] loaded {len(rows):,} SFT rows from {train_file}")

    # 3. Tokenizer & dataset
    tokenizer = AutoTokenizer.from_pretrained(repo_id, revision=revision)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    t_tok0 = time.perf_counter()
    dataset = AssistantOnlySFTDataset(rows, tokenizer, max_seq_len=max_seq_len)
    print(
        f"[exp_a] tokenized in {time.perf_counter()-t_tok0:.1f}s | "
        f"non_pad_tokens={dataset.total_non_pad_tokens:,} | "
        f"supervised_tokens={dataset.total_supervised_tokens:,} | "
        f"truncated={dataset.truncated_count} | prefix_mismatch={dataset.prefix_mismatch_count}"
    )
    assert dataset.truncated_count == 0, f"Unexpected truncation: {dataset.truncated_count}"
    assert dataset.prefix_mismatch_count == 0, f"Chat template prefix mismatch: {dataset.prefix_mismatch_count}"

    # 4. Load base model in BF16 (do NOT modify base weights; disable HF hub kernels/triton on Windows)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        revision=revision,
        dtype=torch.bfloat16,
    )
    base_model.config.use_cache = False
    base_model.set_use_kernels(False)
    # Prevent transformers 5.x model.train() hook from re-enabling triton liger-kernels on Windows
    base_model.set_use_kernels = lambda *args, **kwargs: None
    base_params = sum(p.numel() for p in base_model.parameters())

    # Snapshot one base weight tensor checksum to verify immutability after LoRA training
    sample_base_param_before = base_model.model.layers[0].self_attn.q_proj.weight.detach().clone().cpu()

    peft_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["alpha"]),
        lora_dropout=float(lora_cfg["dropout"]),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(lora_cfg["target_modules"]),
    )
    model = get_peft_model(base_model, peft_config)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[exp_a] base_params={base_params:,} | trainable_lora_params={trainable_params:,} | "
        f"total_unmerged={total_params:,} (<=500M: {total_params <= 500_000_000})"
    )
    assert total_params <= 500_000_000, f"Parameter cap exceeded: {total_params}"

    # Compute warmup steps explicitly (Transformers 5.x prefers warmup_steps over deprecated warmup_ratio)
    steps_per_epoch = math.ceil(len(dataset) / (batch_size * grad_accum))
    max_steps = args.smoke_steps if is_smoke else -1
    total_opt_steps = args.smoke_steps if is_smoke else int(math.ceil(steps_per_epoch * epochs))
    warmup_steps = max(1, int(total_opt_steps * float(sft_cfg["warmup_ratio"])))

    train_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=epochs,
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type=str(sft_cfg["lr_scheduler_type"]),
        warmup_steps=warmup_steps,
        weight_decay=float(sft_cfg["weight_decay"]),
        bf16=bool(sft_cfg["bf16"]),
        activation_checkpointing=bool(sft_cfg["gradient_checkpointing"]),
        activation_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1 if is_smoke else int(sft_cfg["logging_steps"]),
        save_strategy="no" if is_smoke else "epoch",
        save_total_limit=1,
        report_to=[],
        seed=seed,
        data_seed=seed,
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=dataset,
        data_collator=DynamicPadCollator(pad_token_id=tokenizer.pad_token_id),
    )

    t_train0 = time.perf_counter()
    train_output = trainer.train()
    elapsed_sec = time.perf_counter() - t_train0

    # Verify base weights were untouched
    sample_base_param_after = model.base_model.model.model.layers[0].self_attn.q_proj.weight.detach().cpu()
    base_weights_unchanged = torch.equal(sample_base_param_before, sample_base_param_after)
    assert base_weights_unchanged, "CRITICAL: Base model weights were modified!"

    # Verify finite training loss
    train_loss = float(train_output.training_loss)
    if not math.isfinite(train_loss):
        raise RuntimeError(f"Non-finite training loss detected: {train_loss}")

    peak_vram_mib = torch.cuda.max_memory_allocated() / (1024**2)
    vm_end = psutil.virtual_memory()
    proc_rss_gib = psutil.Process().memory_info().rss / (1024**3)

    # Save LoRA adapter ONLY (never merge, never overwrite base checkpoint)
    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    # Save training summary & logs
    summary = {
        "experiment": cfg["experiment"]["name"],
        "mode": "smoke" if is_smoke else "full",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_repo_id": repo_id,
        "model_revision": revision,
        "base_params": base_params,
        "trainable_lora_params": trainable_params,
        "total_unmerged_params": total_params,
        "base_weights_unchanged": base_weights_unchanged,
        "train_file": str(train_file),
        "num_examples": len(dataset),
        "non_pad_tokens_per_epoch": dataset.total_non_pad_tokens,
        "supervised_tokens_per_epoch": dataset.total_supervised_tokens,
        "truncated_count": dataset.truncated_count,
        "prefix_mismatch_count": dataset.prefix_mismatch_count,
        "epochs": epochs if not is_smoke else 0.0,
        "global_steps": train_output.global_step,
        "train_loss": round(train_loss, 6),
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "learning_rate": lr,
        "warmup_steps": warmup_steps,
        "max_seq_len": max_seq_len,
        "bf16": True,
        "gradient_checkpointing": bool(sft_cfg["gradient_checkpointing"]),
        "peak_vram_mib": round(peak_vram_mib, 2),
        "ram_start_avail_gib": round(vm_start.available / (1024**3), 2),
        "ram_end_avail_gib": round(vm_end.available / (1024**3), 2),
        "process_rss_gib": round(proc_rss_gib, 3),
        "elapsed_sec": round(elapsed_sec, 2),
        "adapter_dir": str(adapter_dir),
        "log_history": trainer.state.log_history,
    }
    log_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if not is_smoke:
        save_loss_curve(trainer.state.log_history, Path("reports/figures/exp_a_direct_sft_loss.png"))
        append_resource_csv(
            Path("logs/resource_usage.csv"),
            {
                "timestamp_utc": summary["timestamp_utc"],
                "stage": "Week2_ExpA",
                "event_type": "direct_sft_lora_full",
                "dataset_or_model": f"elsewhere_atlas_v2/{repo_id}",
                "revision": revision,
                "student_tokens_processed": dataset.total_non_pad_tokens,
                "teacher_tokens_processed": 0,
                "batch_size": batch_size,
                "grad_accum": grad_accum,
                "epochs": epochs,
                "steps": train_output.global_step,
                "train_loss": round(train_loss, 6),
                "peak_vram_mib": round(peak_vram_mib, 2),
                "avail_ram_gib": round(vm_end.available / (1024**3), 2),
                "duration_sec": round(elapsed_sec, 2),
                "status": "completed",
                "notes": f"LoRA r={lora_cfg['r']} alpha={lora_cfg['alpha']} supervised_tokens={dataset.total_supervised_tokens}",
            },
        )

    print(
        f"[exp_a] DONE | loss={train_loss:.4f} | steps={train_output.global_step} | "
        f"peak_vram={peak_vram_mib:.1f} MiB | rss={proc_rss_gib:.2f} GiB | "
        f"elapsed={elapsed_sec:.1f}s | base_unchanged={base_weights_unchanged}"
    )


if __name__ == "__main__":
    main()
