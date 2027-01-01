"""Convert HuggingFace SmolLM2 checkpoints to GGUF (Q8_0 and Q4_K_M) and verify <= 600 MB cap."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONVERTER = ROOT / "tools" / "llama.cpp" / "src" / "convert_hf_to_gguf.py"
QUANTIZER = ROOT / "tools" / "llama.cpp" / "bin" / "llama-quantize.exe"
MAX_BYTES = 600 * 1024 * 1024


def quantize_one(name: str, src_dir: Path, out_dir: Path, quants: list[str], keep_f16: bool = False) -> dict:
    assert src_dir.exists(), f"Missing model dir: {src_dir}"
    out_dir.mkdir(parents=True, exist_ok=True)
    f16_path = out_dir / f"{name}-f16.gguf"

    t0 = time.perf_counter()
    print(f"[{name}] Converting {src_dir} -> {f16_path.name}...")
    subprocess.run(
        [sys.executable, str(CONVERTER), str(src_dir), "--outfile", str(f16_path), "--outtype", "f16"],
        check=True,
    )
    conv_sec = time.perf_counter() - t0
    results = {"name": name, "src_dir": str(src_dir), "f16_bytes": f16_path.stat().st_size, "convert_sec": round(conv_sec, 1), "quants": {}}

    for q in quants:
        q_path = out_dir / f"{name}-{q}.gguf"
        tq = time.perf_counter()
        print(f"[{name}] Quantizing -> {q_path.name}...")
        subprocess.run([str(QUANTIZER), str(f16_path), str(q_path), q], check=True)
        sz = q_path.stat().st_size
        mb = sz / (1024 * 1024)
        mb_dec = sz / 1_000_000
        ok = sz <= MAX_BYTES
        results["quants"][q] = {
            "path": str(q_path),
            "bytes": sz,
            "mib": round(mb, 2),
            "mb_decimal": round(mb_dec, 2),
            "under_600_mb": ok,
            "quant_sec": round(time.perf_counter() - tq, 1),
        }
        print(f"[{name}] {q}: {mb:.2f} MiB ({mb_dec:.2f} MB) | <=600MB: {ok}")

    if not keep_f16 and f16_path.exists():
        f16_path.unlink()
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="A,B,C", help="Comma-separated subset of A,B,C")
    parser.add_argument("--quants", default="Q8_0,Q4_K_M")
    parser.add_argument("--out-root", type=Path, default=Path("models/gguf"))
    parser.add_argument("--keep-f16", action="store_true")
    args = parser.parse_args()

    mapping = {
        "A": ("student_a_v5", Path("models/student_a/final_best")),
        "B": ("student_b_v5", Path("models/student_b/final_best")),
        "C": ("student_c_v5", Path("models/student_c_v5_packed/BEST_V5_60pct")),
    }
    quants = [q.strip() for q in args.quants.split(",") if q.strip()]
    summary = {}
    for key in [m.strip().upper() for m in args.models.split(",") if m.strip()]:
        if key not in mapping:
            raise ValueError(f"Unknown model key: {key}")
        name, src = mapping[key]
        summary[key] = quantize_one(name, src, args.out_root / f"student_{key.lower()}", quants, keep_f16=args.keep_f16)

    out_json = args.out_root / "quantization_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved summary -> {out_json}")


if __name__ == "__main__":
    main()
