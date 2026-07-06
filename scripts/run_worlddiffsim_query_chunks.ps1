param(
  [string]$WorldsJson = "data\manifests\worlds.json",
  [string]$QueriesJson = "data\manifests\queries.json",
  [string]$OutputCsv = "outputs\worldcompat_experiments\t1-t10\01_worlddiffsim_style_ranking.csv",
  [string]$OutputDetailCsv = "outputs\worldcompat_experiments\t1-t10\01_worlddiffsim_style_detail.csv",
  [string]$CacheCsv = "outputs\worldcompat_experiments\t1-t10\cache_worlddiffsim_pairwise.csv",
  [string]$DecomposedCsv = "outputs\worldcompat_experiments\t1-t10\03_vlm_decomposed_scores.csv",
  [string]$FusionCsv = "outputs\worldcompat_experiments\t1-t10\04_fusion_ranking.csv",
  [string]$FusionJson = "outputs\worldcompat_experiments\t1-t10\04_fusion_ranking.json",
  [string]$Python = ".\.venv\Scripts\python.exe",
  [string]$UtilityPython = ".\.venv\Scripts\python.exe",
  [switch]$NoBytecode,
  [int]$ChunkPairs = 25,
  [int]$StopAfterChunks = 0,
  [int]$TopK = 3,
  [string]$QueryAgg = "all_pairs_topk",
  [int]$ImageSize = 512,
  [string]$TargetBlock = "up_blocks",
  [int]$TargetLayer = 0,
  [int]$TargetStep = 600,
  [string]$FeatureType = "query",
  [string]$Similarity = "cosine",
  [int]$Seed = 2334,
  [string]$Device = "auto",
  [double]$Alpha = 0.4,
  [double]$Beta = 0.6,
  [double]$UnknownThreshold = 0.45,
  [int]$SleepSeconds = 12,
  [int]$MaxRetry = 5,
  [bool]$UseDynamoStub = $true
)

$ErrorActionPreference = "Stop"
$env:WORLDDIFFSIM_ALLOW_WINDOWS_TORCH = "1"
$env:WORLDDIFFSIM_FAST_EXIT = "1"
$env:TORCHDYNAMO_DISABLE = "1"
$env:TORCH_COMPILE_DISABLE = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
if ($UseDynamoStub) {
  $env:WORLDDIFFSIM_STUB_DYNAMO = "1"
} else {
  Remove-Item Env:\WORLDDIFFSIM_STUB_DYNAMO -ErrorAction SilentlyContinue
}

function Normalize-PathText([string]$PathText) {
  return (($PathText -replace "\\", "/") -replace "/+", "/")
}

function Load-JsonList($Path, $Key) {
  $data = Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json
  if ($data -is [array]) {
    return @($data)
  }
  if ($null -ne $data.$Key) {
    return @($data.$Key)
  }
  throw "$Path must be a JSON list or contain '$Key'."
}

function Get-ValidRefs($WorldsJsonPath) {
  $refs = New-Object System.Collections.Generic.HashSet[string]
  foreach ($world in (Load-JsonList $WorldsJsonPath "worlds")) {
    $paths = @()
    if ($null -ne $world.reference_images) { $paths = @($world.reference_images) }
    elseif ($null -ne $world.ref_images) { $paths = @($world.ref_images) }
    foreach ($path in $paths) {
      if (Test-Path -LiteralPath $path) {
        [void]$refs.Add((Normalize-PathText $path))
      }
    }
  }
  return $refs
}

function Get-QueryImages($Query) {
  $images = New-Object System.Collections.Generic.HashSet[string]
  if ($null -ne $Query.image_paths) {
    foreach ($path in @($Query.image_paths)) {
      if (Test-Path -LiteralPath $path) {
        [void]$images.Add((Normalize-PathText $path))
      }
    }
  }
  return $images
}

function Load-CacheRows($CachePath) {
  if (-not (Test-Path -LiteralPath $CachePath)) {
    return @()
  }
  return @(Import-Csv -LiteralPath $CachePath)
}

function Count-QueryDone($Rows, $QueryImages, $Refs) {
  $keys = New-Object System.Collections.Generic.HashSet[string]
  foreach ($row in $Rows) {
    $queryImage = Normalize-PathText $row.query_image
    $refImage = Normalize-PathText $row.reference_image
    if ($QueryImages.Contains($queryImage) -and $Refs.Contains($refImage)) {
      $key = @(
        $queryImage,
        $refImage,
        $row.target_block,
        $row.target_layer,
        $row.target_step,
        $row.feature_type,
        $row.similarity,
        $row.image_size,
        $row.seed
      ) -join "`t"
      [void]$keys.Add($key)
    }
  }
  return $keys.Count
}

function Refresh-Outputs {
  $rankFromCacheArgs = @()
  if ($NoBytecode) { $rankFromCacheArgs += "-B" }
  $rankFromCacheArgs += @(
    "scripts\rank_worlddiffsim_from_cache.py",
    "--worlds_json", $WorldsJson,
    "--queries_json", $QueriesJson,
    "--cache_csv", $CacheCsv,
    "--output_csv", $OutputCsv,
    "--output_detail_csv", $OutputDetailCsv,
    "--topk", $TopK,
    "--query_agg", $QueryAgg
  )
  & $UtilityPython @rankFromCacheArgs
  if ($LASTEXITCODE -ne 0) { throw "rank_worlddiffsim_from_cache.py failed with exit code $LASTEXITCODE" }

  if (Test-Path -LiteralPath $DecomposedCsv) {
    $fusionArgs = @()
    if ($NoBytecode) { $fusionArgs += "-B" }
    $fusionArgs += @(
      "scripts\fuse_worlddiffsim_scores.py",
      "--style_csv", $OutputCsv,
      "--semantic_csv", $DecomposedCsv,
      "--output_csv", $FusionCsv,
      "--output_json", $FusionJson,
      "--alpha", $Alpha,
      "--beta", $Beta,
      "--semantic_score_column", "semantic_score",
      "--unknown_threshold", $UnknownThreshold
    )
    & $UtilityPython @fusionArgs
    if ($LASTEXITCODE -ne 0) { throw "fuse_worlddiffsim_scores.py failed with exit code $LASTEXITCODE" }
  }
  return

  & $UtilityPython scripts\rank_worlddiffsim_from_cache.py `
    --worlds_json $WorldsJson `
    --queries_json $QueriesJson `
    --cache_csv $CacheCsv `
    --output_csv $OutputCsv `
    --output_detail_csv $OutputDetailCsv `
    --topk $TopK `
    --query_agg $QueryAgg
  if ($LASTEXITCODE -ne 0) { throw "rank_worlddiffsim_from_cache.py failed with exit code $LASTEXITCODE" }

  if (Test-Path -LiteralPath $DecomposedCsv) {
    & $UtilityPython scripts\fuse_worlddiffsim_scores.py `
      --style_csv $OutputCsv `
      --semantic_csv $DecomposedCsv `
      --output_csv $FusionCsv `
      --output_json $FusionJson `
      --alpha $Alpha `
      --beta $Beta `
      --semantic_score_column semantic_score `
      --unknown_threshold $UnknownThreshold
    if ($LASTEXITCODE -ne 0) { throw "fuse_worlddiffsim_scores.py failed with exit code $LASTEXITCODE" }
  }
}

function Get-CacheStatus([string]$CharacterId = "") {
  $cmd = @()
  if ($NoBytecode) { $cmd += "-B" }
  $cmd += @(
    "scripts\worlddiffsim_cache_status.py",
    "--worlds_json", $WorldsJson,
    "--queries_json", $QueriesJson,
    "--cache_csv", $CacheCsv
  )
  if (-not [string]::IsNullOrWhiteSpace($CharacterId)) {
    $cmd += @("--character_id", $CharacterId)
  }
  $jsonText = & $UtilityPython @cmd
  if ($LASTEXITCODE -ne 0) { throw "worlddiffsim_cache_status.py failed with exit code $LASTEXITCODE" }
  return ($jsonText | ConvertFrom-Json)
}

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $CacheCsv) | Out-Null
$queries = Load-JsonList $QueriesJson "queries"
$totalStatus = Get-CacheStatus
Write-Host "Expected total pairwise rows: $($totalStatus.total_expected)"

$chunksDone = 0
foreach ($query in $queries) {
  $characterId = [string]$query.character_id
  if ([string]::IsNullOrWhiteSpace($characterId)) { $characterId = [string]$query.query_id }
  if ([string]::IsNullOrWhiteSpace($characterId)) { continue }

  $status = Get-CacheStatus $characterId
  $expected = [int]$status.queries[0].expected
  if ($expected -le 0) { continue }

  while ($true) {
    $status = Get-CacheStatus $characterId
    $before = [int]$status.queries[0].done
    Write-Host "[$characterId] before $before/$expected"
    if ($before -ge $expected) { break }

    $after = $before
    $code = 1
    for ($attempt = 1; $attempt -le $MaxRetry; $attempt++) {
      if ($SleepSeconds -gt 0) {
        Write-Host "sleep $SleepSeconds seconds before chunk"
        Start-Sleep -Seconds $SleepSeconds
      }
      $rankArgs = @()
      if ($NoBytecode) { $rankArgs += "-B" }
      $rankArgs += @("-X", "faulthandler", "scripts\rank_worlddiffsim_pairwise.py")
      & $Python @rankArgs `
        --worlds_json $WorldsJson `
        --queries_json $QueriesJson `
        --output_csv $OutputCsv `
        --output_detail_csv $OutputDetailCsv `
        --topk $TopK `
        --query_agg $QueryAgg `
        --image_size $ImageSize `
        --target_block $TargetBlock `
        --target_layer $TargetLayer `
        --target_step $TargetStep `
        --feature_type $FeatureType `
        --similarity $Similarity `
        --seed $Seed `
        --device $Device `
        --cache_csv $CacheCsv `
        --only_character_id $characterId `
        --max_new_pairs $ChunkPairs
      $code = $LASTEXITCODE

      $status = Get-CacheStatus $characterId
      $after = [int]$status.queries[0].done
      Write-Host "[$characterId] after $after/$expected; exit=$code; attempt=$attempt/$MaxRetry"
      Refresh-Outputs
      if ($after -gt $before) { break }
      if ($attempt -lt $MaxRetry) {
        $retrySleep = [Math]::Max($SleepSeconds * 2, 20)
        Write-Host "no progress; wait $retrySleep seconds then retry"
        Start-Sleep -Seconds $retrySleep
      }
    }

    $chunksDone += 1
    if ($StopAfterChunks -gt 0 -and $chunksDone -ge $StopAfterChunks) {
      Write-Host "Stopped after $chunksDone chunks by request."
      exit 0
    }
    if ($after -le $before) {
      throw "No WorldDiffSim cache progress for $characterId."
    }
  }
}

Refresh-Outputs
Write-Host "WorldDiffSim cache is complete."
