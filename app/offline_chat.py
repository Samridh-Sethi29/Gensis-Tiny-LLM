"""Neutron Star — Final Offline CPU-Only Multi-Student CLI Application.

Supports all three independent quantized Tiny LLMs (Q8_0 GGUF, <= 600 MB each):
- Student A: FictionalQA
- Student B: RepLiQA (repliqa_0 ONLY)
- Student C: The Elsewhere Atlas

Strictly enforces official deployment constraints:
- CPU-only (`-ngl 0`), offline (`--offline`), closed-book, no retrieval/tools/teacher
- 4 CPU threads (`-t 4`, `-tb 4`), 1,024-token context (`-c 1024`)
- Greedy decoding (`temperature: 0.0`), max 64 generated tokens
- One question at a time, zero conversation history (`cache_prompt: false`, `-np 1`)

Usage:
    # Interactive mode
    .train-venv\\Scripts\\python.exe app/offline_chat.py --student A

    # Single-question mode
    .train-venv\\Scripts\\python.exe app/offline_chat.py --student C --question "Who founded ..."
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER_EXE = ROOT / "tools" / "llama.cpp" / "bin" / "llama-server.exe"

MODELS = {
    "A": {
        "name": "Student A — FictionalQA (v6, 77.0% Q8_0)",
        "gguf": ROOT / "models" / "gguf" / "student_a" / "student_a_v6-Q8_0.gguf",
    },
    "B": {
        "name": "Student B — RepLiQA repliqa_0 ONLY (v6, 34.0% Q8_0)",
        "gguf": ROOT / "models" / "gguf" / "student_b" / "student_b_v6-Q8_0.gguf",
    },
    "C": {
        "name": "Student C — The Elsewhere Atlas (v5, 60.6% Q8_0)",
        "gguf": ROOT / "models" / "gguf" / "student_c" / "student_c_v5-Q8_0.gguf",
    },
}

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
    raise RuntimeError(f"llama-server did not start at {url}")


def ask_once(base_url: str, question: str, max_tokens: int = 64) -> tuple[str, float]:
    prompt_body = OFFICIAL_PROMPT.format(question=question.strip())
    payload = json.dumps({
        "messages": [{"role": "user", "content": prompt_body}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "cache_prompt": False,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    raw = (data["choices"][0]["message"].get("content") or "").strip()
    pred = raw.splitlines()[0].strip() if raw else ""
    return pred, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Neutron Star offline CPU-only QA app.")
    parser.add_argument("--student", choices=["A", "B", "C"], required=True)
    parser.add_argument("--gguf", type=Path, default=None, help="Optional override path to GGUF file.")
    parser.add_argument("--question", default=None, help="Single question (omit for interactive REPL).")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ctx-size", type=int, default=1024)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--port", type=int, default=8091)
    args = parser.parse_args()

    cfg = MODELS[args.student]
    gguf_path = args.gguf or cfg["gguf"]
    if not SERVER_EXE.exists():
        print(f"ERROR: Missing llama-server.exe at {SERVER_EXE}", file=sys.stderr)
        sys.exit(1)
    if not gguf_path.exists():
        print(f"ERROR: Missing GGUF model at {gguf_path}", file=sys.stderr)
        sys.exit(1)

    size_mb = gguf_path.stat().st_size / 1_000_000
    base_url = f"http://127.0.0.1:{args.port}"
    cmd = [
        str(SERVER_EXE),
        "-m", str(gguf_path),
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
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_for_health(base_url, timeout=60.0)
        if args.question is not None:
            ans, dt = ask_once(base_url, args.question, max_tokens=args.max_tokens)
            print(ans)
            print(f"[{cfg['name']} | {size_mb:.1f} MB | {dt:.3f}s | CPU offline, {args.threads} threads]", file=sys.stderr)
            return

        print(f"=== {cfg['name']} ===")
        print(f"Model: {gguf_path.name} ({size_mb:.1f} MB) | CPU-only offline | {args.threads} threads | ctx={args.ctx_size}")
        print("Type a question and press Enter (type 'exit' or Ctrl+C to quit).\n")
        while True:
            try:
                q = input("Question> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not q:
                continue
            if q.lower() in {"exit", "quit"}:
                break
            ans, dt = ask_once(base_url, q, max_tokens=args.max_tokens)
            print(f"Answer> {ans}  ({dt:.3f}s)\n")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
