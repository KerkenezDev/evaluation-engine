# Third-Party Notices & Attributions

This document lists the third-party software and models used by or bundled with **Kerkenez Evaluation Engine** (`KerkenezDev/evaluation-engine`).

## License Boundary Summary

| Scope | License | Full Text |
| :--- | :--- | :--- |
| Original repository code, scripts, prompts, grammars, eval & training pipelines, CI workflows, docs | **MIT License** | [`LICENSE`](LICENSE) |
| Bundled fine-tuned model weights (`model.gguf` / `kerkenez-eval-qwen3-1.7b-IQ4_XS.gguf`) | **Apache License 2.0** | [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt) (`LICENSE-APACHE-2.0.txt` in bundle) |
| Vendored & stripped `llama-server.exe` runtime (`ggml-org/llama.cpp` `b10000`) | **MIT License** | [`engine/LICENSE`](engine/LICENSE) (`LICENSE.llama.cpp` in bundle) |
| Attribution & modification summary | Notice | [`NOTICE`](NOTICE) |

---

## Bundled Runtime & Vendored Libraries

| Component | Version / Commit | Copyright / Author | License | Source / Path |
| :--- | :--- | :--- | :--- | :--- |
| [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) | `b10000` (`47a39665e7081dc482feec169961acc09750a5c4`) | (c) 2023-2026 The ggml authors | MIT License | [`engine/LICENSE`](engine/LICENSE) |
| [`nlohmann/json`](https://github.com/nlohmann/json) | Vendored in `engine/` | (c) 2013-2025 Niels Lohmann | MIT License | [`engine/licenses/LICENSE-jsonhpp`](engine/licenses/LICENSE-jsonhpp) |
| [`yhirose/cpp-httplib`](https://github.com/yhirose/cpp-httplib) | Vendored in `engine/` | (c) 2017 yhirose | MIT License | [`engine/vendor/cpp-httplib/LICENSE`](engine/vendor/cpp-httplib/LICENSE) |
| [`mackron/miniaudio`](https://github.com/mackron/miniaudio) | `v0.11.25` (vendored header) | David Reid (`mackron@gmail.com`) | Public Domain / MIT-0 | [`engine/vendor/miniaudio/miniaudio.h`](engine/vendor/miniaudio/miniaudio.h) |
| [`nothings/stb`](https://github.com/nothings/stb) (`stb_image.h`) | Vendored header | Sean Barrett & contributors | MIT / Public Domain (Unlicense) | [`engine/vendor/stb/stb_image.h`](engine/vendor/stb/stb_image.h) |
| [`sheredom/subprocess.h`](https://github.com/sheredom/subprocess.h) | Vendored header | Neil Henning (`sheredom`) | Unlicense / Public Domain | [`engine/vendor/sheredom/subprocess.h`](engine/vendor/sheredom/subprocess.h) |

> **Runtime modifications:** Only `ggml-cpu` and `ggml-vulkan` backends are retained in `engine/`. `vulkan-1.dll` is delay-loaded and guarded via `LoadLibraryA("vulkan-1.dll")` in `ggml_backend_vk_reg()` so hosts without Vulkan drivers fall back seamlessly to portable AVX2 CPU execution.

---

## Bundled Model & Offline Synthesis Pipeline

| Model | Role | Copyright / Publisher | License | Modifications |
| :--- | :--- | :--- | :--- | :--- |
| [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) | Base model for bundled `model.gguf` | Qwen Team, Alibaba Cloud / Alibaba Group | Apache License 2.0 ([`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt)) | Unsloth QLoRA fine-tuning (bilingual EN/TR/mixed `mental-eval.v1` telemetry encoding) + domain `imatrix`-calibrated `IQ4_XS` GGUF quantization |
| [`Qwen/Qwen2.5-7B-Instruct-AWQ`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ) | Offline synthetic English generator & structured JSON rubric labeler (not bundled) | Qwen Team, Alibaba Cloud / Alibaba Group | Apache License 2.0 | None (used only offline during synthesis) |
| [`Helsinki-NLP/opus-mt-tc-big-en-tr`](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-tr) | Offline English→Turkish neural translator (not bundled) | Helsinki-NLP | CC-BY-4.0 / Apache-2.0 | None (used only offline during synthesis) |

---

## Training & Evaluation Data

100% of training and evaluation data was synthetically generated (**zero** real or private user journal entries, messages, or personal information were ever read, stored, or used). Generated datasets are excluded from version control and release bundles; only the trained model weights and reproducible generation scripts are distributed.
