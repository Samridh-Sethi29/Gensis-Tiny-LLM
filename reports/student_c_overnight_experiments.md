# Neutron Star — Student C Overnight Experiments Comparison

**Date (UTC):** `2026-12-29`  
**Evaluation Set:** All `500` unmodified official Elsewhere Atlas `practice` questions (`450` answerable + `50` `UNKNOWN`)  
**Official Scorer:** `data/raw/elsewhere_atlas/score.py` (exact deterministic matching)  
**Machine-Readable CSV:** [`reports/student_c_overnight_results.csv`](student_c_overnight_results.csv)

---

## 1. Complete Experimental Results Table

| Experiment | Method | Total Params | Accuracy | Raw Score | Marks (`/20`) | Ans Correct (`450`) | `UNKNOWN` Correct (`50`) | Abstained Ans (`0`) | Wrong (`-0.125`) | Loss | Duration | Peak VRAM | Peak RSS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Untouched baseline | — | `361.8M` | `0.00%` (`0`) | `-0.1250` | `0.00` | `0` | `0` | `0` | `500` | — | — | `717 MiB` | `0.94 GiB` |
| Exp B: CPT-only | LoRA `r=16` | `370.5M` | `0.40%` (`2`) | `-0.1205` | `0.00` | `2` | `0` | `0` | `498` | `1.3695` | `47.6 min` | `2,320 MiB` | `0.62 GiB` |
| Exp A: Direct SFT | LoRA `r=16` v2 | `370.5M` | `8.40%` (`42`) | `-0.0190` | `0.00` | `23` | `19` | `46` | `412` | `1.2374` | `40.4 min` | `2,001 MiB` | `0.76 GiB` |
| Exp B: CPT→SFT ep1 | LoRA `r=16` v2 | `370.5M` | `7.00%` (`35`) | `-0.0418` | `0.00` | `27` | `8` | `18` | `447` | `1.0023` | `35.1 min` | `2,001 MiB` | `0.88 GiB` |
| Exp B+1: CPT→SFT ep2 *(prev best)* | LoRA `r=16` v2 | `370.5M` | `8.80%` (`44`) | `-0.0145` | `0.00` | `26` | `18` | `46` | `410` | `0.8037` | `69.2 min` | `2,002 MiB` | `0.87 GiB` |
| Exp B+2: CPT→SFT ep3 *(best factual)* | LoRA `r=16` v2 | `370.5M` | `8.80%` (`44`) | `-0.0208` | `0.00` | **`34`** | `10` | `21` | `435` | `~0.74` | *(above)* | `2,002 MiB` | `0.87 GiB` |
| **Exp C: Full FT v3 ep1** | Full FT `Adafactor` v3 | `361.8M` | `10.60%` (`53`) | `+0.0060` | `+0.12` | `27` | `26` | `47` | `400` | `1.0268` | `91.3 min` | `2,165 MiB` | `1.54 GiB` |
| Exp C: Full FT v3 ep2 | Full FT `Adafactor` v3 | `361.8M` | `10.00%` (`50`) | `-0.0013` | `0.00` | `25` | `25` | `45` | `405` | `~0.81` | *(above)* | `2,165 MiB` | `1.54 GiB` |
| **Exp D: Full FT v3 + `UNKNOWN`×2 (WINNER)** | Full FT `Adafactor` v3 | **`361.8M`** | **`11.00%` (`55`)** | **`+0.0155`** | **`+0.31`** | `20` | **`35` (`70%`)** | **`67`** | **`378`** | **`0.7867`** | `53.8 min` | `2,165 MiB` | `0.81 GiB` |

---

## 2. Failed Attempt Logged
- **Initial `exp_c_full_ft_v3` launch:** Raised `ValueError: optimizer must support momentum or beta1 with cycle_momentum option enabled` in PyTorch `OneCycleLR`. Fixed cleanly in 1 line by passing `cycle_momentum=False` for `Adafactor`.
