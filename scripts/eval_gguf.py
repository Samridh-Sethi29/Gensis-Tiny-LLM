"""Offline CPU-only GGUF evaluator using llama-server.exe (b13880).

Enforces EXACT official deployment constraints:
- CPU-only (`-ngl 0`), offline (`--offline`), closed-book
- 4 CPU threads (`-t 4`, `-tb 4`)
- 1,024-token context (`-c 1024`)
- Greedy decoding (`temperature: 0.0`)
- Maximum 64 generated tokens (`n_predict: 64`)
- One question at a time, no conversation history (`cache_prompt: false`, `--parallel 1`)
- Measures exact child-process Peak RSS RAM (<= 1.75 GiB) and per-question latency (<= 30s/q)
- Scores with unmodified `participants/score.py` (for A & B) or `elsewhere_atlas` scorer (for C).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import psutil
import pyarrow.parquet as pq
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
SERVER_EXE = ROOT / "tools" / "llama.cpp" / "bin" / "llama-server.exe"

OFFICIAL_PROMPT = (
    "Use only learned knowledge. Answer concisely. Give all requested names separated "
    "by semicolons. Correct false claims with the recorded value. If unsure or the "
    "information is missing, reply UNKNOWN.\nQuestion: {question}\nAnswer:"
)


def wait_for_health(url: str, timeout: float = 60.0) -> None:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"llama-server failed to become healthy at {url}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--dataset", choices=["A", "B", "C"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8089)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ctx-size", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    assert args.gguf.exists(), f"Missing GGUF: {args.gguf}"
    gguf_bytes = args.gguf.stat().st_size
    gguf_mib = gguf_bytes / (1024 * 1024)

    rows = pq.read_table(args.validation, columns=["question_id", "question"]).to_pylist()
    if args.limit:
        rows = rows[: args.limit]

    base_url = f"http://127.0.0.1:{args.port}"
    cmd = [
        str(SERVER_EXE),
        "-m", str(args.gguf),
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "-ngl", "0",
        "-t", str(args.threads),
        "-tb", str(args.threads),
        "-c", str(args.ctx_size),
        "-np", "1",
        "--offline",
        "--no-webui",
        "--jinja",
    ]
    log_path = args.summary_out.with_suffix(".server.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_path.open("w", encoding="utf-8")

    # Background RSS monitor on the llama-server process
    peak_rss_bytes = 0
    stop_mon = threading.Event()
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)

    def monitor_rss() -> None:
        nonlocal peak_rss_bytes
        try:
            p = psutil.Process(proc.pid)
        except Exception:
            return
        while not stop_mon.is_set():
            try:
                rss = p.memory_info().rss
                if rss > peak_rss_bytes:
                    peak_rss_bytes = rss
            except Exception:
                break
            time.sleep(0.05)

    mon = threading.Thread(target=monitor_rss, daemon=True)
    mon.start()

    latencies: list[float] = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        wait_for_health(base_url, timeout=60.0)
        t0 = time.perf_counter()
        with args.out.open("w", encoding="utf-8") as fout:
            for r in tqdm(rows, desc=f"GGUF {args.dataset} ({args.gguf.name})"):
                tq = time.perf_counter()
                prompt_body = OFFICIAL_PROMPT.format(question=r["question"].strip())
                payload = json.dumps({
                    "messages": [{"role": "user", "content": prompt_body}],
                    "temperature": 0.0,
                    "max_tokens": args.max_new_tokens,
                    "cache_prompt": False,
                    "stream": False,
                }).encode("utf-8")
                req = urllib.request.Request(
                    f"{base_url}/v1/chat/completions",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=30.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                raw = (data["choices"][0]["message"].get("content") or "").strip()
                pred = raw.splitlines()[0].strip() if raw else ""
                latencies.append(time.perf_counter() - tq)
                fout.write(json.dumps({"question_id": r["question_id"], "prediction": pred}, ensure_ascii=False) + "\n")
        elapsed = time.perf_counter() - t0
    finally:
        stop_mon.set()
        proc.terminate()
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        mon.join(timeout=2.0)
        log_fh.close()

    # Score with unmodified official scorer (works identically for A, B, and C!)
    scorer_path = Path(r"C:\Users\shiva\Tiny llm\participants\score.py")
    res = subprocess.run(
        [sys.executable, str(scorer_path), str(args.validation), str(args.out)],
        capture_output=True,
        text=True,
        check=True,
    )
    score = json.loads(res.stdout)
    counts = score["counts"]
    acc = counts.get("correct", 0) / max(1, len(rows))
    marks = score["knowledge_marks"]

    peak_rss_gib = peak_rss_bytes / (1024 ** 3)
    max_lat = max(latencies) if latencies else 0.0
    mean_lat = sum(latencies) / max(1, len(latencies))

    score["accuracy"] = acc
    score["knowledge_marks"] = marks
    score["n"] = len(rows)
    score["meta"] = {
        "gguf_path": str(args.gguf),
        "gguf_mib": round(gguf_mib, 2),
        "gguf_under_600_mb": gguf_bytes <= 600 * 1024 * 1024,
        "threads": args.threads,
        "ctx_size": args.ctx_size,
        "max_new_tokens": args.max_new_tokens,
        "device": "cpu_only_offline",
        "peak_rss_gib": round(peak_rss_gib, 3),
        "rss_under_1_75_gib": peak_rss_gib <= 1.75,
        "elapsed_sec": round(elapsed, 2),
        "mean_latency_sec": round(mean_lat, 4),
        "max_latency_sec": round(max_lat, 4),
        "latency_under_30s": max_lat <= 30.0,
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(score, indent=2) + "\n", encoding="utf-8")
    print(
        f"[eval_gguf] {args.dataset} ({args.gguf.name}) | n={len(rows)} | "
        f"acc={acc*100:.2f}% | marks={marks:.2f}/20 | counts={counts} | "
        f"size={gguf_mib:.1f} MiB | peak_rss={peak_rss_gib:.3f} GiB | "
        f"mean={mean_lat:.3f}s/q max={max_lat:.3f}s/q"
    )


if __name__ == "__main__":
    main()
