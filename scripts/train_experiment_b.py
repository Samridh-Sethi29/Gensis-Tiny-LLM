"""Experiment B: CPT -> SFT with LoRA on Dataset C (The Elsewhere Atlas).

Controlled comparison pair for Experiment A (`configs/exp_c_direct_sft.yaml`):
- Stage 1 (CPT): Untouched SmolLM2-360M-Instruct + LoRA r=16 -> train 1 epoch on all
  90,111 raw corpus passages (`data/training/dataset_c/cpt_corpus.jsonl`). Save
  intermediate adapter to `models/student_c/exp_b_cpt_only/adapter/`.
- Stage 2 (SFT): Continue training the SAME LoRA adapter on the IDENTICAL
  63,902 verified SFT examples (`data/training/dataset_c/sft_verified_qa.jsonl`),
  identical ChatML template, identical assistant-only loss masking, and identical
  SFT hyperparameters as Experiment A. Save final adapter to
  `models/student_c/exp_b_cpt_then_sft/adapter/`.

Usage:
    .train-venv\\Scripts\\python.exe scripts/train_experiment_b.py --stage cpt --batch-size 16 --grad-accum 1
    .train-venv\\Scripts\\python.exe scripts/train_experiment_b.py --stage sft --batch-size 16 --grad-accum 1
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
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from scripts.train_experiment_a import (
    AssistantOnlySFTDataset,
    DynamicPadCollator,
    append_resource_csv,
)


class RawTextCPTDataset(Dataset):
    """Causal LM dataset for raw corpus Continued Pretraining (CPT)."""

    def __init__(self, rows: list[dict[str, Any]], tokenizer, max_seq_len: int = 256) -> None:
        self.samples: list[dict[str, list[int]]] = []
        self.total_non_pad_tokens = 0
        self.truncated_count = 0
        eos_id = tokenizer.eos_token_id

        for r in rows:
            ids = tokenizer.encode(r["text"], add_special_tokens=False)
            if eos_id is not None:
                ids = ids + [eos_id]
            if len(ids) > max_seq_len:
                self.truncated_count += 1
                ids = ids[:max_seq_len]
            self.total_non_pad_tokens += len(ids)
            self.samples.append(
                {
                    "input_ids": ids,
                    "attention_mask": [1] * len(ids),
                    "labels": list(ids),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


def save_loss_curve(log_history: list[dict[str, Any]], out_png: Path, title: str) -> None:
    steps = [h["step"] for h in log_history if "loss" in h]
    losses = [h["loss"] for h in log_history if "loss" in h]
    if not steps:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4.5))
    plt.plot(steps, losses, linewidth=1.6, label="Train Loss")
    plt.xlabel("Optimizer Step")
    plt.ylabel("Loss")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def run_stage(stage: str, config_path: Path, batch_size: int | None, grad_accum: int | None) -> None:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_cfg = cfg["model"]
    lora_cfg = cfg["lora"]
    stage_cfg = cfg["stages"][stage]
    seed = int(cfg["experiment"]["seed"])
    set_seed(seed)
    random.seed(seed)

    bs = int(batch_size or stage_cfg["per_device_train_batch_size"])
    ga = int(grad_accum or stage_cfg["gradient_accumulation_steps"])
    max_seq_len = int(stage_cfg["max_seq_len"])
    epochs = float(stage_cfg["num_train_epochs"])
    lr = float(stage_cfg["learning_rate"])
    repo_id = model_cfg["repo_id"]
    revision = model_cfg["revision"]
    out_dir = Path(stage_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(f"logs/experiment_b_{stage}_training.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    train_file = Path(stage_cfg["train_file"])
    assert "practice" not in str(train_file).lower() and "validation" not in str(train_file).lower()
    rows = [json.loads(line) for line in train_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"[exp_b:{stage}] loaded {len(rows):,} rows from {train_file}")

    tokenizer = AutoTokenizer.from_pretrained(repo_id, revision=revision)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    t_tok0 = time.perf_counter()
    if stage == "cpt":
        dataset = RawTextCPTDataset(rows, tokenizer, max_seq_len=max_seq_len)
        supervised_tokens = dataset.total_non_pad_tokens
        print(
            f"[exp_b:cpt] tokenized in {time.perf_counter()-t_tok0:.1f}s | "
            f"tokens={dataset.total_non_pad_tokens:,} | truncated={dataset.truncated_count}"
        )
    else:
        dataset = AssistantOnlySFTDataset(rows, tokenizer, max_seq_len=max_seq_len)
        supervised_tokens = dataset.total_supervised_tokens
        print(
            f"[exp_b:sft] tokenized in {time.perf_counter()-t_tok0:.1f}s | "
            f"non_pad_tokens={dataset.total_non_pad_tokens:,} | "
            f"supervised_tokens={dataset.total_supervised_tokens:,} | "
            f"truncated={dataset.truncated_count} | prefix_mismatch={dataset.prefix_mismatch_count}"
        )
        assert dataset.prefix_mismatch_count == 0
    assert dataset.truncated_count == 0

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    vm_start = psutil.virtual_memory()

    base_model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        revision=revision,
        dtype=torch.bfloat16,
    )
    base_model.config.use_cache = False
    base_model.set_use_kernels(False)
    base_model.set_use_kernels = lambda *a, **k: None
    sample_base_before = base_model.model.layers[0].self_attn.q_proj.weight.detach().clone().cpu()
    base_params = sum(p.numel() for p in base_model.parameters())

    if stage == "cpt":
        peft_config = LoraConfig(
            r=int(lora_cfg["r"]),
            lora_alpha=int(lora_cfg["alpha"]),
            lora_dropout=float(lora_cfg["dropout"]),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(lora_cfg["target_modules"]),
        )
        model = get_peft_model(base_model, peft_config)
    else:
        cpt_adapter_dir = Path(cfg["stages"]["cpt"]["output_dir"]) / "adapter"
        if not cpt_adapter_dir.exists():
            raise FileNotFoundError(f"CPT adapter not found at {cpt_adapter_dir}")
        model = PeftModel.from_pretrained(base_model, str(cpt_adapter_dir), is_trainable=True)
        print(f"[exp_b:sft] initialized trainable LoRA from CPT adapter: {cpt_adapter_dir}")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params <= 500_000_000
    print(f"[exp_b:{stage}] base={base_params:,} | trainable={trainable_params:,} | total_unmerged={total_params:,}")

    steps_per_epoch = math.ceil(len(dataset) / (bs * ga))
    total_steps = int(math.ceil(steps_per_epoch * epochs))
    warmup_steps = max(1, int(total_steps * float(stage_cfg["warmup_ratio"])))

    train_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=bs,
        gradient_accumulation_steps=ga,
        learning_rate=lr,
        lr_scheduler_type=str(stage_cfg["lr_scheduler_type"]),
        warmup_steps=warmup_steps,
        weight_decay=float(stage_cfg["weight_decay"]),
        bf16=bool(stage_cfg["bf16"]),
        activation_checkpointing=bool(stage_cfg["gradient_checkpointing"]),
        activation_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=int(stage_cfg["logging_steps"]),
        save_strategy="no",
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

    t0 = time.perf_counter()
    train_output = trainer.train()
    elapsed = time.perf_counter() - t0

    sample_base_after = model.base_model.model.model.layers[0].self_attn.q_proj.weight.detach().cpu()
    base_unchanged = torch.equal(sample_base_before, sample_base_after)
    assert base_unchanged, "Base weights were modified!"

    train_loss = float(train_output.training_loss)
    if not math.isfinite(train_loss):
        raise RuntimeError(f"Non-finite loss: {train_loss}")

    peak_vram = torch.cuda.max_memory_allocated() / (1024**2)
    vm_end = psutil.virtual_memory()
    rss_gib = psutil.Process().memory_info().rss / (1024**3)

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    summary = {
        "experiment": f"exp_b_{stage}",
        "stage": stage,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_repo_id": repo_id,
        "model_revision": revision,
        "base_params": base_params,
        "trainable_lora_params": trainable_params,
        "total_unmerged_params": total_params,
        "base_weights_unchanged": base_unchanged,
        "num_examples": len(dataset),
        "non_pad_tokens": dataset.total_non_pad_tokens,
        "supervised_tokens": supervised_tokens,
        "epochs": epochs,
        "global_steps": train_output.global_step,
        "train_loss": round(train_loss, 6),
        "batch_size": bs,
        "grad_accum": ga,
        "learning_rate": lr,
        "peak_vram_mib": round(peak_vram, 2),
        "ram_start_avail_gib": round(vm_start.available / (1024**3), 2),
        "ram_end_avail_gib": round(vm_end.available / (1024**3), 2),
        "process_rss_gib": round(rss_gib, 3),
        "elapsed_sec": round(elapsed, 2),
        "adapter_dir": str(adapter_dir),
        "log_history": trainer.state.log_history,
    }
    log_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_loss_curve(
        trainer.state.log_history,
        Path(f"reports/figures/exp_b_{stage}_loss.png"),
        f"Experiment B ({stage.upper()}) Loss Curve — SmolLM2-360M-Instruct LoRA r=16",
    )
    append_resource_csv(
        Path("logs/resource_usage.csv"),
        {
            "timestamp_utc": summary["timestamp_utc"],
            "stage": f"Week2_ExpB_{stage.upper()}",
            "event_type": f"{stage}_lora_full",
            "dataset_or_model": f"elsewhere_atlas_v2/{repo_id}",
            "revision": revision,
            "student_tokens_processed": dataset.total_non_pad_tokens,
            "teacher_tokens_processed": 0,
            "batch_size": bs,
            "grad_accum": ga,
            "epochs": epochs,
            "steps": train_output.global_step,
            "train_loss": round(train_loss, 6),
            "peak_vram_mib": round(peak_vram, 2),
            "avail_ram_gib": round(vm_end.available / (1024**3), 2),
            "duration_sec": round(elapsed, 2),
            "status": "completed",
            "notes": f"LoRA r={lora_cfg['r']} alpha={lora_cfg['alpha']} supervised_tokens={supervised_tokens}",
        },
    )
    print(
        f"[exp_b:{stage}] DONE | loss={train_loss:.4f} | steps={train_output.global_step} | "
        f"peak_vram={peak_vram:.1f} MiB | rss={rss_gib:.2f} GiB | elapsed={elapsed:.1f}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment B: CPT -> SFT (LoRA BF16).")
    parser.add_argument("--config", type=Path, default=Path("configs/exp_c_cpt_then_sft.yaml"))
    parser.add_argument("--stage", choices=["cpt", "sft"], required=True)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    args = parser.parse_args()
    run_stage(args.stage, args.config, args.batch_size, args.grad_accum)


if __name__ == "__main__":
    main()
