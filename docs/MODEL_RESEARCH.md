# Model Research, Bilingual Pipeline & Live `b10000` Benchmarks

## Goal
Train a compact, privacy-preserving, bilingual (`EN` / `TR` / mixed TR-EN) telemetry encoder derived from `Qwen/Qwen3-1.7B` (Apache 2.0) to power **KerkenezMental**'s offline **Evaluation** step on `llama.cpp b10000` (`--reasoning off`, GBNF-constrained).

## Dataset Pipeline (`2,333` Synthetic Rows — Zero Real User Data)
Key empirical lessons discovered during Colab synthesis:
1. **Self-describing JSON + structured decoding (`StructuredOutputsParams`)** with 6 calibrated few-shot examples raised teacher labeling validity from **~7%** (zero-shot raw DSL) to **98.7%** (`EN=1,026/1,039`, `adv=120/120`, 0 parse failures).
2. **EN-first + dedicated neural translation (`Helsinki-NLP/opus-mt-tc-big-en-tr`):** Creative high-temperature Turkish generation and even `temp=0.1` EN→TR translation from `Qwen2.5-7B-Instruct-AWQ` introduced severe Turkish hallucinations and CJK script drift. Switching to `opus-mt-tc-big-en-tr` (`fp16`, `num_beams=4`, sentence-split) produced `959/960` clean, natural Turkish translations with `0` CJK characters.
3. **Grammatically clean mixed TR/EN:** Built by sentence-alternating parallel EN/TR twin pairs plus targeted everyday loanword swaps (`deadline`, `meeting`, `burnout`, `anxiety`, `boundary`, `focus`, `mood`).
4. **Domain bias fix:** Clarifying `CRT` strictly as leisure hobbies/art/music/gaming (never work/school projects) lowered `CRT` share to **8.7%**.
5. **Leak-free group split:** All twins share `group_id`; train/val split keeps all twins of a scenario on the same side (`GROUPS_OVERLAP=0`).

Final split: **`train=2,109`**, **`val=224`**, **`total=2,333`** (`en=1,093`, `tr=1,020`, `mixed=220`).
Golden eval (`eval/golden_eval.jsonl`): **`120`** cases (`en=50`, `tr=50`, `mixed=20`, incl. `40` parallel EN/TR twin pairs and `20` adversarial prompt-injection + fake PII cases).

## Training Setup (Colab Tesla T4 16 GB, Unsloth QLoRA)
- Base: `Qwen/Qwen3-1.7B` (`enable_thinking=False`)
- LoRA: `r=32`, `alpha=64`, `target_modules=[q,k,v,o,gate,up,down]`, `load_in_4bit=True`, `lr=2e-4`, cosine schedule, `epochs=2`, effective batch `16` (`2 x 8`), `optim=adamw_8bit`, assistant-only loss masking.
- Training time: `1,850.6 s` (~30.8 min), final `train_loss=0.3835`.
- Total Colab CU spent across all runs/retries: **`4.58 CU`** (`78.83` → `74.25`).

## Golden Evaluation Results (`120` Cases)

| Model / Mode | Schema Pass | Axis MAE | `M` MAE | `R` MAE | Dom F1 | Pat F1 | EN↔TR MAE | EN↔TR Pat F1 | `<think>` | Refusal | PII Leak | Avg ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_qwen3_17b` (HF) | 95.00% | 3.072 | 3.454 | 2.681 | 0.151 | 0.335 | 0.220* | 0.641 | 0.0% | 0.0% | 0.0% | 1,600.8 |
| `ft_qwen3_17b` (HF BF16) | 99.17% | 0.702 | 0.538 | 0.538 | 0.630 | 0.660 | 0.571 | 0.753 | 0.0% | 0.0% | 0.0% | 1,661.8 |
| `IQ4_XS` unguided (`b10000`) | 99.17% | 0.682 | 0.538 | 0.471 | 0.619 | 0.670 | 0.561 | 0.764 | 0.0% | 0.0% | 0.0% | 220.8 |
| **`IQ4_XS` + GBNF (`b10000`)** | **100.00%** | **0.679** | **0.533** | **0.475** | **0.622** | **0.670** | **0.561** | **0.764** | **0.0%** | **0.0%** | **0.0%** | **170.8** |

\*`base_qwen3_17b` collapsed toward near-constant numeric outputs across EN and TR inputs (hence `axis_mae=3.072` and `domain_f1=0.151`).

### Per-Language Breakdown (`IQ4_XS` + GBNF on `b10000`)

| Language | Cases | Schema Pass | Axis MAE | Domain F1 | Pattern F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `en` | 50 | **100.0%** | **0.617** | **0.647** | **0.665** |
| `mixed` | 20 | **100.0%** | **0.550** | **0.625** | **0.672** |
| `tr` | 50 | **100.0%** | **0.791** | **0.597** | **0.675** |

## Runtime Resource & Fallback Verification
- **Vulkan GPU (`127.0.0.1:18788`):** Cold start `3,829 ms`, Working Set `1,371.5 MB` (Peak `1,391.8 MB`, Private `1,729.4 MB`), average **`170.8 ms/entry`** with GBNF.
- **AVX2 CPU Fallback (`-CpuOnly`):** Cold start `1,177 ms`:
  - `EN`: `M7 E6 T2 I1 O1 F2 R8 | D:REC | P:COP` (`1,024 ms`)
  - `TR`: `M2 E1 T8 I3 O7 F2 R1 | D:OVR,ST | P:CAT,PHY` (`762 ms`)
  - `MIX`: `M3 E2 T7 I3 O5 F2 R1 | D:OVR,ST | P:CAT,PHY` (`775 ms`)

## Exported Artifacts (`models/kerkenez-eval-qwen3-1.7b.manifest.json`)
- **`kerkenez-eval-qwen3-1.7b-IQ4_XS.gguf`** (**shipped**): `963.58 MB`, `sha256: 975a3486253276b1d0cc7b62925a4eff16681ec2436c66d8c995906f19bf1555`
- `kerkenez-eval-qwen3-1.7b-Q4_K_M.gguf` (archival manifest ref only): `1,056.11 MB`, `sha256: 6d2b0715539f476d7138109eb0dd3185f1be2ea7cb101222d75a70087990d581`

Raw benchmark JSONs: `docs/results/base_qwen3_17b.json`, `docs/results/ft_qwen3_17b.json`, `docs/results/gguf_qwen3_17b_IQ4_XS_b10000_unguided.json`, `docs/results/gguf_qwen3_17b_IQ4_XS_b10000_gbnf.json`.
