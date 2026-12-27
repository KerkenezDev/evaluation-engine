## Kerkenez Evaluation Engine `v1.0.0`

Self-contained, offline drop-in local AI telemetry encoder (`KerkenezDev/evaluation-engine`) for **KerkenezMental** — **one pinned engine + one fine-tuned bilingual model**.

Converts raw, private journal entries (English, Turkish, or mixed TR/EN) into single-line, zero-PII **`mental-eval.v1`** coded telemetry (`M/E/T/I/O/F/R` + closed `D:` domain and `P:` pattern codes) on dedicated loopback port **`18788`**.

### What's Bundled (Single Shipped Model Policy)

| Component | Artifact | Size | License | SHA-256 |
| :--- | :--- | ---: | :--- | :--- |
| **Engine** | Stripped `ggml-org/llama.cpp` `b10000` (`llama-server.exe`, AVX2 + delay-loaded Vulkan w/ automatic CPU fallback) | ~55.6 MB | MIT | Built reproducibly by GitHub Actions |
| **Model** | `kerkenez-eval-qwen3-1.7b-IQ4_XS.gguf` (packaged as `model.gguf`) | 963.58 MB | Apache 2.0 | `975a3486253276b1d0cc7b62925a4eff16681ec2436c66d8c995906f19bf1555` |
| **Contract** | `bundle.json`, `grammars/mental-eval.v1.gbnf`, `prompts/mental_eval.system.txt`, `run-blackbox.ps1` | < 10 KB | MIT | See `SHA256SUMS.txt` |

- **Windows asset:** `kerkenez-evaluation-engine-win-x64.zip` (+ `.sha256` sidecar, standalone `bundle.json`, and `SHA256SUMS.txt`)
- **Linux asset:** `kerkenez-evaluation-engine-linux-x64.tar.gz` (+ `.sha256` sidecar; runtime + grammar + prompt + notices)
- **Install path:** `%LOCALAPPDATA%\Programs\Kerkenez\EvaluationEngine\` (strictly self-contained; never checks other folders)

### Headline Benchmarks (120-Case Bilingual Golden Suite)

| Metric | `base_qwen3_17b` (HF) | `ft_qwen3_17b` (BF16) | **`IQ4_XS` + GBNF (`b10000`)** |
| :--- | ---: | ---: | ---: |
| Schema Pass | 95.00% | 99.17% | **100.00%** |
| Axis MAE (0–9) | 3.072 | 0.702 | **0.679** (`M=0.533`, `R=0.475`, `MIX=0.550`, `EN=0.617`, `TR=0.791`) |
| Domain F1 | 0.151 | 0.630 | **0.622** |
| Pattern F1 | 0.335 | 0.660 | **0.670** (`TR=0.675`, `MIX=0.672`, `EN=0.665`) |
| EN↔TR Parity (40 pairs) | — | 0.571 | **0.561** (`pat_agree=0.764`) |
| `<think>` / Refusal / PII Leak | 0% / 0% / 0% | 0% / 0% / 0% | **0% / 0% / 0%** |
| Avg Latency (Vulkan GPU) | 1,600.8 ms | 1,661.8 ms | **170.8 ms / entry** |

- **Vulkan GPU:** Cold start `3.83 s`, Working Set `1,371.5 MB` (Peak `1,391.8 MB`)
- **AVX2 CPU Fallback (`-CpuOnly`):** Cold start `1.18 s`, verified across EN, TR, and mixed TR/EN entries

### Quickstart

```powershell
# Extract kerkenez-evaluation-engine-win-x64.zip into %LOCALAPPDATA%\Programs\Kerkenez\EvaluationEngine\
.\run-blackbox.ps1           # Vulkan GPU with automatic AVX2 CPU fallback (port 18788)
.\run-blackbox.ps1 -CpuOnly  # Force portable AVX2 CPU execution
```

### Licensing & Privacy

- **Original code, prompts, grammars, scripts & docs:** MIT License (`LICENSE`)
- **Bundled fine-tuned weights (`model.gguf`):** Apache License 2.0 — derivative of `Qwen/Qwen3-1.7B` (`NOTICE`, `LICENSE-APACHE-2.0.txt`)
- **Runtime (`llama-server.exe`):** MIT License (`LICENSE.llama.cpp`)
- **Zero private user data** was used in training or evaluation; all 2,333 training rows and 120 golden evaluation cases were synthetically generated.
