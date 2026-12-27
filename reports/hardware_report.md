# Neutron Star — Week 2: Hardware & CUDA Training Environment Report

**Updated (UTC):** `2026-12-27T16:47:54Z`  
**Host OS:** Windows 11 (`AMD64`, 12 logical CPU cores)  
**Isolated CUDA Training Environment (`.train-venv`):** Created & verified (`Python 3.12.10`)  
**Frozen Dependencies:** [`logs/train_venv_freeze.txt`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/logs/train_venv_freeze.txt)  
**Machine-Readable CUDA Report:** [`logs/cuda_detection_report.json`](file:///c:/Users/shiva/Tiny%20llm/Gensis-Tiny-LLM/logs/cuda_detection_report.json)

---

## 1. Verified Training Stack (`.train-venv`, No `bitsandbytes`)

| Package | Installed Version |
| :--- | :--- |
| `torch` | `2.14.1+cu126` |
| `transformers` | `5.27.1` |
| `datasets` | `5.2.0` |
| `accelerate` | `1.16.0` |
| `trl` | `1.20.0` |
| `peft` | `0.22.0` |
| `safetensors` | `0.8.0` |

*Kept strictly separate from the CPU-only data-processing environment (`requirements.txt`).*

---

## 2. Live CUDA & Hardware Verification

| Component | Measured Value | Status |
| :--- | :--- | :--- |
| **CUDA Available** | `true` | PASS |
| **GPU** | `NVIDIA GeForce RTX 4050 Laptop GPU` | PASS |
| **GPU VRAM Total / Free** | `6,140.5 MiB` / `5,080.0 MiB` free | PASS (~4.96 GiB free) |
| **BF16 Support** | `true` (`selected_precision: bfloat16`) | PASS |
| **CUDA BF16 Matmul Test** | `true` | PASS |
| **Disk (`C:\`)** | `202.02 GiB` free / `475.28 GiB` total | PASS |
| **System RAM Total / Available** | `15.61 GiB` / **`0.77 GiB` free (`95.0%` used)** | **STOP GATE — BELOW 3.0 GiB THRESHOLD** |

---

## 3. Why We Stopped Before Downloading / Loading Model Weights

1. **System RAM Safety Gate:** Only **`0.77 GiB`** of host RAM was free during the PyTorch CUDA check (minimum recommended: `3.0 GiB`). Loading `SmolLM2-360M-Instruct` (`~690 MiB` BF16 weights plus PyTorch/HF overhead) right now risks heavy Windows pagefile thrashing or an OOM crash.
2. **Checkpoint Approval Gate:** `HuggingFaceTB/SmolLM2-360M-Instruct` (`a10cc1512eabd3dde888204e902eca88bddb4951`) is recorded as **`PENDING_PROVISIONAL`** — technical selection is not organizer approval.

### Action to Proceed
Close heavy background apps (browsers/IDEs/VMs) until `avail_ram_gib >= 3.0`, confirm checkpoint approval, and re-run:
```powershell
.\.train-venv\Scripts\python.exe -m src.check_train_env
```
