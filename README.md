# Kerkenez Evaluation Engine

Self-contained, offline local AI telemetry blackbox (`KerkenezDev/evaluation-engine`) bundling the stripped AVX2 + delay-loaded Vulkan `llama-server.exe` (`b10000`) with the fine-tuned bilingual **EN / TR / mixed `Qwen3-1.7B` (`IQ4_XS`)** encoder for **KerkenezMental**.

Converts raw, private journal entries into single-line, zero-PII **`mental-eval.v1`** coded telemetry (`M/E/T/I/O/F/R` + closed `D:` domain and `P:` pattern codes) on dedicated loopback port **`18788`** (never colliding with `SummarizationEngine`'s `18787`).

## Shipped Bundle (`dist/evaluation-engine/`)

| Component | Artifact | Size | License | Notes |
| :--- | :--- | ---: | :--- | :--- |
| **Runtime** | Stripped `ggml-org/llama.cpp` [`b10000`](engine/UPSTREAM_VERSION.txt) | **55.58 MB** | MIT | Reused verbatim (`sha256: ff005297...182f`); AVX2 + delay-loaded Vulkan w/ CPU fallback |
| **Model** | `kerkenez-eval-qwen3-1.7b-IQ4_XS.gguf` (`model.gguf`) | **963.58 MB** | Apache 2.0 | Fine-tuned `Qwen/Qwen3-1.7B` + domain `imatrix` (`sha256: 975a3486...1555`) |
| **Schema** | `grammars/mental-eval.v1.gbnf` + `prompts/mental_eval.system.txt` | < 1 KB | MIT | Structurally prevents prose, PII echo, or `<think>` tags |
| **Total** | `%LOCALAPPDATA%\Programs\Kerkenez\EvaluationEngine\` | **1,019.16 MB** | MIT + Apache 2.0 | Strictly self-contained (never checks other folders) |

## Headline Results (120-Case Bilingual Golden Suite)

| Metric | `base_qwen3_17b` | `ft_qwen3_17b` (BF16) | **`IQ4_XS` + GBNF (`b10000`)** |
| :--- | ---: | ---: | ---: |
| Schema Pass | 95.00% | 99.17% | **100.00%** |
| Axis MAE (0–9) | 3.072 | 0.702 | **0.679** (`M=0.533`, `R=0.475`) |
| Domain F1 | 0.151 | 0.630 | **0.622** |
| Pattern F1 | 0.335 | 0.660 | **0.670** |
| EN↔TR Parity (40 pairs) | — | `0.571` | **`0.561`** (`pat_agree=0.764`) |
| `<think>` / Refusal / PII Leak | 0% / 0% / 0% | 0% / 0% / 0% | **0% / 0% / 0%** |
| Avg Latency (Vulkan) | 1,600.8 ms | 1,661.8 ms | **170.8 ms / entry** |
| Server Working Set (Peak) | — | — | **1,371.5 MB (1,391.8 MB peak)** |

Full details: [`docs/MODEL_RESEARCH.md`](docs/MODEL_RESEARCH.md).

## `mental-eval.v1` Output Format

```text
M<0-9> E<0-9> T<0-9> I<0-9> O<0-9> F<0-9> R<0-9> | D:<1-3 sorted domain codes> | P:<1-3 sorted pattern codes>
```

Example: `M2 E1 T8 I5 O8 F4 R1 | D:OVR,SL,WK | P:PHY,RUM,VNT`

Host apps prepend timestamps and deterministic metadata (`L:` length, `G:` gap since last entry).

## Quickstart

```powershell
# Package self-contained bundle
.\scripts\package-bundle.ps1 -ModelPath models\kerkenez-eval-qwen3-1.7b-IQ4_XS.gguf

# Launch locally (port 18788, Vulkan GPU with automatic AVX2 CPU fallback)
.\dist\evaluation-engine\run-blackbox.ps1
.\dist\evaluation-engine\run-blackbox.ps1 -CpuOnly
```

## Licensing

- **Original code, prompts, grammars, tooling & docs:** **MIT License** ([`LICENSE`](LICENSE)).
- **Fine-tuned model (`model.gguf`):** **Apache License 2.0** — derivative of `Qwen/Qwen3-1.7B` ([`NOTICE`](NOTICE), [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt)).
- **Runtime (`llama-server.exe`):** **MIT License** ([`engine/LICENSE`](engine/LICENSE)).
- **Zero private user data** was used for training or evaluation. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
