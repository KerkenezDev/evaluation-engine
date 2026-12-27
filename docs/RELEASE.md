# Release Runbook (`KerkenezDev/evaluation-engine`)

Releases are built and published **exclusively via GitHub Actions** ([`.github/workflows/build-and-release.yml`](../.github/workflows/build-and-release.yml)) — never upload local build binaries to GitHub Releases.

## Single Shipped Model Policy

Only the winning **`IQ4_XS`** model is shipped in release bundles:

- **File:** `kerkenez-eval-qwen3-1.7b-IQ4_XS.gguf` (packaged inside the bundle as `model.gguf`)
- **Size:** `963.58 MB`
- **SHA-256:** `975a3486253276b1d0cc7b62925a4eff16681ec2436c66d8c995906f19bf1555`
- **License:** Apache License 2.0 (derivative of `Qwen/Qwen3-1.7B`)

`Q4_K_M` and other local experiments are intentionally excluded from user releases.

## 1. Repository Variables

The `IQ4_XS` GGUF (`963.58 MB`) is hosted as an immutable pre-release asset (`weights-v1`) and fetched by CI during release packaging with strict SHA-256 verification.

In **GitHub Repo → Settings → Secrets and variables → Actions → Variables**:
- `MODEL_GGUF_URL` = `https://github.com/KerkenezDev/evaluation-engine/releases/download/weights-v1/kerkenez-eval-qwen3-1.7b-IQ4_XS.gguf`
- `MODEL_GGUF_SHA256` = `975a3486253276b1d0cc7b62925a4eff16681ec2436c66d8c995906f19bf1555`
- `MODEL_ID` = `kerkenez-eval-qwen3-1.7b`
- `MODEL_QUANT` = `IQ4_XS`

## 2. Tag & Publish Release (`v1.0.0`)

```powershell
git tag -a v1.0.0 -m "Kerkenez Evaluation Engine v1.0.0 (b10000 AVX2+Vulkan + Bilingual Qwen3-1.7B IQ4_XS)"
git push origin v1.0.0
```

Wait for the GitHub Actions workflow (`gh run watch`), then verify the published release assets:

```powershell
gh release view v1.0.0 --repo KerkenezDev/evaluation-engine
```

Expected assets attached to `v1.0.0`:
- `kerkenez-evaluation-engine-win-x64.zip` (self-contained engine + `model.gguf` + `grammars/` + `prompts/` + `bundle.json` + legal notices + `SHA256SUMS.txt`)
- `kerkenez-evaluation-engine-win-x64.zip.sha256`
- `bundle.json`
- `SHA256SUMS.txt`
- `kerkenez-evaluation-engine-linux-x64.tar.gz` (Linux AVX2+Vulkan runtime + `grammars/` + `prompts/` + legal notices + `SHA256SUMS.txt`)
- `kerkenez-evaluation-engine-linux-x64.tar.gz.sha256`

## 3. Drop-In Contract

- **Install Directory:** `%LOCALAPPDATA%\Programs\Kerkenez\EvaluationEngine\` (strictly self-contained)
- **Loopback Port:** `18788` (distinct from `SummarizationEngine`'s `18787`)
- **Schema / Grammar:** `mental-eval.v1` / `grammars/mental-eval.v1.gbnf`
