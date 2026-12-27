#Requires -Version 5.1
<#
.SYNOPSIS
    Assembles a self-contained drop-in blackbox release folder (dist/evaluation-engine/)
    containing the stripped llama-server binary, pinned model.gguf, GBNF grammar,
    system prompt, bundle.json, legal notices, and SHA256SUMS.txt.
#>
param(
    [string]$EngineDir = "build/release",
    [string]$ModelPath = "",
    [string]$ModelId = "kerkenez-eval-qwen3-1.7b",
    [string]$Quant = "IQ4_XS",
    [string]$EngineVersion = "1.0.0",
    [int]$DefaultPort = 18788,
    [string]$UpstreamTag = "",
    [string]$OutDir = "dist/evaluation-engine"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path $PSScriptRoot -Parent

$engineFull = if ([System.IO.Path]::IsPathRooted($EngineDir)) { $EngineDir } else { Join-Path $RepoRoot $EngineDir }
$outFull = if ([System.IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path $RepoRoot $OutDir }

$exeSrc = Join-Path $engineFull "llama-server.exe"
if (-not (Test-Path $exeSrc)) { throw "Built engine not found: $exeSrc" }

if (Test-Path $outFull) { Remove-Item -Recurse -Force $outFull }
New-Item -ItemType Directory -Force -Path $outFull | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $outFull "grammars") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $outFull "prompts") | Out-Null

# Copy engine binary
Copy-Item $exeSrc -Destination $outFull
Get-ChildItem $engineFull -Filter "*.dll" -ErrorAction SilentlyContinue | Copy-Item -Destination $outFull

# Copy grammar & system prompt
Copy-Item (Join-Path $RepoRoot "configs/grammars/mental-eval.v1.gbnf") -Destination (Join-Path $outFull "grammars/mental-eval.v1.gbnf")
Copy-Item (Join-Path $RepoRoot "configs/prompts/mental_eval.system.txt") -Destination (Join-Path $outFull "prompts/mental_eval.system.txt")

# Copy legal notices & launcher helper
$legalFiles = @(
    @{ Src = "LICENSE";                 Dst = "LICENSE" },
    @{ Src = "NOTICE";                  Dst = "NOTICE" },
    @{ Src = "LICENSES/Apache-2.0.txt"; Dst = "LICENSE-APACHE-2.0.txt" },
    @{ Src = "THIRD_PARTY_NOTICES.md";  Dst = "THIRD_PARTY_NOTICES.md" },
    @{ Src = "engine/LICENSE";          Dst = "LICENSE.llama.cpp" }
)
foreach ($lf in $legalFiles) {
    $srcPath = Join-Path $RepoRoot $lf.Src
    if (-not (Test-Path $srcPath)) { throw "Required legal file missing: $srcPath" }
    Copy-Item $srcPath -Destination (Join-Path $outFull $lf.Dst)
}
Copy-Item (Join-Path $PSScriptRoot "run-blackbox.ps1") -Destination $outFull

if (-not $UpstreamTag) {
    $verFile = Join-Path $RepoRoot "engine/UPSTREAM_VERSION.txt"
    if (Test-Path $verFile) {
        $line = Get-Content $verFile | Where-Object { $_ -match "^tag=" } | Select-Object -First 1
        if ($line) { $UpstreamTag = ($line -replace "^tag=", "").Trim() }
    }
}

$exeHash = (Get-FileHash (Join-Path $outFull "llama-server.exe") -Algorithm SHA256).Hash.ToLowerInvariant()
$exeSizeMb = [math]::Round(((Get-Item (Join-Path $outFull "llama-server.exe")).Length / 1MB), 2)

$modelFileName = "model.gguf"
$modelHash = $null
$modelSizeMb = $null
if ($ModelPath) {
    $modelFull = if ([System.IO.Path]::IsPathRooted($ModelPath)) { $ModelPath } else { Join-Path $RepoRoot $ModelPath }
    if (-not (Test-Path $modelFull)) { throw "Model file not found: $modelFull" }
    Copy-Item $modelFull -Destination (Join-Path $outFull $modelFileName)
    $modelHash = (Get-FileHash (Join-Path $outFull $modelFileName) -Algorithm SHA256).Hash.ToLowerInvariant()
    $modelSizeMb = [math]::Round(((Get-Item (Join-Path $outFull $modelFileName)).Length / 1MB), 2)
}

$bundle = [ordered]@{
    schema_version           = 1
    repo                     = "KerkenezDev/evaluation-engine"
    engine_version           = $EngineVersion
    upstream_llama_cpp_tag   = $UpstreamTag
    binary                   = "llama-server.exe"
    binary_sha256            = $exeHash
    binary_size_mb           = $exeSizeMb
    model                    = $modelFileName
    model_id                 = $ModelId
    quant                    = $Quant
    model_sha256             = $modelHash
    model_size_mb            = $modelSizeMb
    telemetry_schema         = "mental-eval.v1"
    grammar_file             = "grammars/mental-eval.v1.gbnf"
    system_prompt_file       = "prompts/mental_eval.system.txt"
    health_endpoint          = "/health"
    chat_endpoint            = "/v1/chat/completions"
    default_host             = "127.0.0.1"
    default_port             = $DefaultPort
    install_dir_localappdata = "Programs\Kerkenez\EvaluationEngine"
    licenses = [ordered]@{
        code        = "MIT"
        runtime     = "MIT"
        model       = "Apache-2.0"
        notice_file = "NOTICE"
    }
    default_args             = @("-m", "{model}", "--host", "{host}", "--port", "{port}", "-ngl", "99", "-c", "4096", "--parallel", "1", "--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--reasoning", "off", "--no-webui", "-lv", "0")
    cpu_fallback_args        = @("-m", "{model}", "--host", "{host}", "--port", "{port}", "-ngl", "0", "-c", "4096", "--parallel", "1", "--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--reasoning", "off", "--no-webui", "-lv", "0")
    hardware_requirements = [ordered]@{
        cpu_isa     = "AVX2"
        gpu_api     = "Vulkan 1.2+ (optional; automatic AVX2 CPU fallback)"
        min_ram_mb  = 2560
        min_vram_mb = 1600
    }
    capabilities = @("mental_eval_v1", "en_tr_mixed")
    recommended_max_chars = [ordered]@{
        entry = 8000
    }
    recommended_sampling = [ordered]@{
        mental_eval = @{ temperature = 0.0; max_tokens = 48 }
    }
}

$bundle | ConvertTo-Json -Depth 6 | Set-Content -Path (Join-Path $outFull "bundle.json") -Encoding UTF8

# Write SHA256SUMS.txt covering all files (including subdirectories)
$baseUri = (Resolve-Path $outFull).Path.TrimEnd('\') + '\'
$sums = Get-ChildItem $outFull -File -Recurse | Where-Object { $_.Name -ne "SHA256SUMS.txt" } | Sort-Object FullName | ForEach-Object {
    $rel = $_.FullName.Substring($baseUri.Length).Replace('\', '/')
    $h = (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    "$h  $rel"
}
$sums | Set-Content -Path (Join-Path $outFull "SHA256SUMS.txt") -Encoding UTF8

Write-Host "[package] Assembled self-contained drop-in blackbox bundle at $outFull"
Get-ChildItem $outFull -File -Recurse | Select-Object @{N='File';E={$_.FullName.Substring($baseUri.Length).Replace('\','/')}}, @{N='MB';E={[math]::Round($_.Length/1MB,2)}} | Format-Table -AutoSize
