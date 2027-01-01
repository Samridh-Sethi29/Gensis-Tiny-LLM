# Neutron Star — Final Offline CPU-Only Application

Pure Python CLI application (`app/offline_chat.py`) running all three independent **Q8_0 GGUF** Tiny LLMs completely offline on CPU via `tools/llama.cpp/bin/llama-server.exe`.

## Compliance Guarantees
- **Offline & closed-book:** `--offline`, `--host 127.0.0.1`, no retrieval, no documents, no teacher, no external APIs
- **CPU-only:** `-ngl 0`, `4` CPU threads (`-t 4 -tb 4`)
- **Context & decoding:** `-c 1024`, greedy (`temperature=0.0`), max `64` new tokens, `cache_prompt=false`, `-np 1` (zero conversation history)
- **Model size:** `386.41 MB` (`368.51 MiB`) each (`≤ 600 MB` cap)
- **Peak CPU RAM:** `0.495–0.665 GiB` (`≤ 1.75 GiB` cap)
- **Latency:** `0.31–0.49 s/question` (`≤ 30 s/q` cap)

## Usage

```powershell
# Interactive REPL
.\.train-venv\Scripts\python.exe app\offline_chat.py --student A
.\.train-venv\Scripts\python.exe app\offline_chat.py --student B
.\.train-venv\Scripts\python.exe app\offline_chat.py --student C

# Single question
.\.train-venv\Scripts\python.exe app\offline_chat.py --student A --question "Your question here"

# Override GGUF file (e.g. test Q4_K_M or v6 candidate)
.\.train-venv\Scripts\python.exe app\offline_chat.py --student A --gguf models\gguf\student_a\student_a_v5-Q4_K_M.gguf
```
