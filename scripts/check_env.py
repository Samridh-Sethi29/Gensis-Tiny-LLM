"""Capture hardware, OS, Python, and ML library versions for reproducibility."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

TRACKED_PACKAGES = [
    "torch",
    "transformers",
    "peft",
    "datasets",
    "accelerate",
    "huggingface-hub",
    "safetensors",
    "sentencepiece",
    "pyyaml",
    "pandas",
    "numpy",
    "tqdm",
    "psutil",
]


def get_package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT_INSTALLED"


def collect_env() -> dict:
    info: dict = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": sys.version,
        "logical_cpus": os.cpu_count(),
        "ram_total_gib": None,
        "gpu": {"available": False, "device_count": 0, "devices": [], "cuda_version": None},
        "packages": {pkg: get_package_version(pkg) for pkg in TRACKED_PACKAGES},
    }

    try:
        import psutil

        info["ram_total_gib"] = round(psutil.virtual_memory().total / (1024**3), 2)
        info["ram_available_gib"] = round(psutil.virtual_memory().available / (1024**3), 2)
    except ImportError:
        pass

    try:
        import torch

        cuda_avail = torch.cuda.is_available()
        devices = []
        if cuda_avail:
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                devices.append(
                    {
                        "index": i,
                        "name": props.name,
                        "vram_gib": round(props.total_memory / (1024**3), 2),
                    }
                )
        info["gpu"] = {
            "available": cuda_avail,
            "device_count": torch.cuda.device_count() if cuda_avail else 0,
            "devices": devices,
            "cuda_version": torch.version.cuda,
        }
    except ImportError:
        pass

    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Record local environment & library versions.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    env = collect_env()
    print(json.dumps(env, indent=2))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved environment snapshot to {args.out}")


if __name__ == "__main__":
    main()
