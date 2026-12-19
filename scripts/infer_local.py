"""Minimal reproducible local inference smoke test with latency & peak RSS tracking."""

from __future__ import annotations

import argparse
import os
import random
import threading
import time
from pathlib import Path

import psutil


def set_seed(seed: int) -> None:
    random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PeakRSSMonitor:
    """Samples process RSS in a background thread to approximate peak RAM usage."""

    def __init__(self, interval_sec: float = 0.05) -> None:
        self.interval_sec = interval_sec
        self.proc = psutil.Process(os.getpid())
        self.peak_bytes = self.proc.memory_info().rss
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            rss = self.proc.memory_info().rss
            if rss > self.peak_bytes:
                self.peak_bytes = rss
            time.sleep(self.interval_sec)

    def __enter__(self) -> "PeakRSSMonitor":
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        rss = self.proc.memory_info().rss
        if rss > self.peak_bytes:
            self.peak_bytes = rss

    @property
    def peak_mib(self) -> float:
        return self.peak_bytes / (1024**2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a reproducible local inference smoke test.")
    parser.add_argument("--model", required=True, help="HF model ID or local path.")
    parser.add_argument("--revision", default=None, help="Exact model commit SHA (recommended).")
    parser.add_argument("--prompt", default="The fictional Velora Research Institute was founded in", help="Test prompt.")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    set_seed(args.seed)
    device = "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    with PeakRSSMonitor() as mem:
        t0 = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            revision=args.revision,
            torch_dtype=dtype,
        ).to(device)
        model.eval()
        load_sec = time.perf_counter() - t0

        total_params = sum(p.numel() for p in model.parameters())

        inputs = tokenizer(args.prompt, return_tensors="pt").to(device)
        prompt_tokens = inputs["input_ids"].shape[1]

        t1 = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_sec = time.perf_counter() - t1

        generated_ids = outputs[0][prompt_tokens:]
        new_tokens = int(generated_ids.shape[0])
        completion = tokenizer.decode(generated_ids, skip_special_tokens=True)

    tok_per_sec = new_tokens / gen_sec if gen_sec > 0 else 0.0
    print("=== Local Inference Smoke Test ===")
    print(f"model          : {args.model}")
    print(f"revision       : {args.revision or 'UNPINNED (pin before training!)'}")
    print(f"device / dtype : {device} / {dtype}")
    print(f"seed           : {args.seed}")
    print(f"total_params   : {total_params:,} ({total_params / 1e6:.2f}M)")
    print(f"load_sec       : {load_sec:.2f}s")
    print(f"gen_sec        : {gen_sec:.2f}s ({new_tokens} new tokens, {tok_per_sec:.2f} tok/s)")
    print(f"peak_rss_mib   : {mem.peak_mib:.1f} MiB")
    print(f"prompt         : {args.prompt!r}")
    print(f"completion     : {completion!r}")


if __name__ == "__main__":
    main()
