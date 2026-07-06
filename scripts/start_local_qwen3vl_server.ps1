param(
    [string]$Model = "Qwen/Qwen3-VL-8B-Instruct",
    [string]$ServerVenv = ".venv_vlm",
    [string]$CacheDir = "E:\hf-cache",
    [int]$Port = 8000,
    [string]$HostAddress = "127.0.0.1"
)

$ErrorActionPreference = "Stop"

$python = Join-Path $ServerVenv "Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Server Python not found: $python"
}

New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null
New-Item -ItemType Directory -Force -Path "E:\qwen3vl_server" | Out-Null

$existing = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($existing) {
    throw "Port $Port is already in use. Stop the existing server first."
}

$env:HF_HOME = $CacheDir
$env:TRANSFORMERS_CACHE = $CacheDir
$env:HF_HUB_ENABLE_HF_TRANSFER = "0"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:TORCHDYNAMO_DISABLE = "1"
$env:TORCH_COMPILE_DISABLE = "1"

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$out = "E:\qwen3vl_server\server_$timestamp.log"
$err = "E:\qwen3vl_server\server_$timestamp.err.log"

$workdir = (Resolve-Path ".").Path
$command = @"
`$env:HF_HOME = '$CacheDir'
`$env:TRANSFORMERS_CACHE = '$CacheDir'
`$env:HF_HUB_ENABLE_HF_TRANSFER = '0'
`$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
`$env:PYTHONDONTWRITEBYTECODE = '1'
`$env:TORCHDYNAMO_DISABLE = '1'
`$env:TORCH_COMPILE_DISABLE = '1'
Set-Location -LiteralPath '$workdir'
for (`$attempt = 1; `$attempt -le 5; `$attempt++) {
  "===== local Qwen3-VL server attempt `$attempt at `$(Get-Date -Format o) =====" *>> '$out'
  & '$python' -B 'scripts\local_qwen3vl_openai_server.py' --model '$Model' --host '$HostAddress' --port '$Port' *>> '$out'
  `$exitCode = `$LASTEXITCODE
  "===== server exited with code `$exitCode =====" *>> '$out'
  Start-Sleep -Seconds 3
}
"@

$process = Start-Process `
    -FilePath "powershell.exe" `
    -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", $command) `
    -WorkingDirectory $workdir `
    -WindowStyle Hidden `
    -PassThru

Write-Host "Started local Qwen3-VL server process $($process.Id)"
Write-Host "Endpoint: http://${HostAddress}:$Port/v1"
Write-Host "Logs: $out"
