# Candidate Student Model Comparison (< 500M Parameters)

> **Rule:** Declare the **exact model revision (commit SHA)** and **obtain organizer approval before training**. Do not train on official datasets with unapproved models.

| Model ID | Exact Revision (SHA) | Params | Architecture | Vocab / Tokenizer | Est. GGUF Q4_K_M | Est. GGUF Q8_0 | Fits ≤ 350 MB Poster? | Fits ≤ 600 MB PDF? | GGUF / ONNX Export | Approval Status |
|---|---|---|---|---|---|---|---|---|---|---|
| `HuggingFaceTB/SmolLM2-135M` | _TBD (pin SHA)_ | ~135M | LlamaForCausalLM | 49,152 (BPE) | ~90–105 MB | ~145–160 MB | Yes (both) | Yes | Supported (llama.cpp / Optimum) | PENDING |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | _TBD (pin SHA)_ | ~135M | LlamaForCausalLM | 49,152 (BPE) | ~90–105 MB | ~145–160 MB | Yes (both) | Yes | Supported | PENDING |
| `HuggingFaceTB/SmolLM2-360M` | _TBD (pin SHA)_ | ~362M | LlamaForCausalLM | 49,152 (BPE) | ~230–270 MB | ~385–410 MB | Q4 Yes / Q8 No | Yes (both) | Supported | PENDING |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | _TBD (pin SHA)_ | ~362M | LlamaForCausalLM | 49,152 (BPE) | ~230–270 MB | ~385–410 MB | Q4 Yes / Q8 No | Yes (both) | Supported | PENDING |
| `Qwen/Qwen2.5-0.5B` | _TBD (pin SHA)_ | ~494M | Qwen2ForCausalLM | 151,936 (BPE) | ~350–400 MB | ~530–560 MB | Tight / Check exact bytes! | Yes (verify) | Supported | PENDING |
| `Qwen/Qwen2.5-0.5B-Instruct` | _TBD (pin SHA)_ | ~494M | Qwen2ForCausalLM | 151,936 (BPE) | ~350–400 MB | ~530–560 MB | Tight / Check exact bytes! | Yes (verify) | Supported | PENDING |

*(Sizes above are rough engineering estimates — verify actual exported file bytes and peak CPU RAM once exported.)*

## Selection Notes

- **Why test `SmolLM2-135M` first for Week 1 smoke testing?** Tiny download, very fast CPU inference, guaranteed headroom under both 350 MB / 1.5 GiB and 600 MB / 1.75 GiB limits.
- **Why consider `SmolLM2-360M` vs `Qwen2.5-0.5B` for real knowledge capacity?** More factual capacity per parameter, **but** watch the exact quantized byte count for `Qwen2.5-0.5B` if the 350 MB poster cap applies. Also note `Qwen2.5`'s large 151k vocab increases embedding parameter share and runtime memory.
- **Action item:** Confirm with organizers whether the final limit is **350 MB / 1.5 GiB** (poster) or **600 MB / 1.75 GiB** (Week 1 PDF), and get exact revision SHA approval before training.
