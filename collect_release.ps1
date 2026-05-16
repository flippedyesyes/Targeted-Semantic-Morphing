$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$releaseRoot = Join-Path $root "github_release"

function Resolve-FirstExistingPath {
    param(
        [string[]]$Candidates
    )
    foreach ($candidate in $Candidates) {
        if ($candidate -and (Test-Path -LiteralPath $candidate)) {
            return $candidate
        }
    }
    return $null
}

$srcCode = Resolve-FirstExistingPath @(
    (Join-Path $root "results\code"),
    (Join-Path $root "code"),
    (Join-Path $root "results\code\scripts")
)

$srcPictures = Resolve-FirstExistingPath @(
    (Join-Path $root "pictures"),
    (Join-Path $root "LaTeX2e+Proceedings+Templates+download\pictures"),
    (Join-Path $root "results\paper_figures")
)

$srcLatexDir = Resolve-FirstExistingPath @(
    (Join-Path $root "LaTeX2e+Proceedings+Templates+download"),
    (Join-Path $root "latex"),
    (Join-Path $root "manuscript")
)

$dstCode = Join-Path $releaseRoot "scripts"
$dstFigures = Join-Path $releaseRoot "figures"
$dstManuscript = Join-Path $releaseRoot "manuscript"

Write-Host "[INFO] root: $root"
Write-Host "[INFO] release: $releaseRoot"
Write-Host "[INFO] code source: $srcCode"
Write-Host "[INFO] figure source: $srcPictures"
Write-Host "[INFO] latex source: $srcLatexDir"

foreach ($dir in @($dstCode, $dstFigures, $dstManuscript)) {
    if (-not (Test-Path -LiteralPath $dir)) {
        New-Item -ItemType Directory -Path $dir | Out-Null
    }
}

if ($srcCode) {
    Write-Host "[COPY] code -> scripts/code"
    $dstCodeRoot = Join-Path $dstCode "code"
    if (Test-Path -LiteralPath $dstCodeRoot) {
        Remove-Item -Recurse -Force -LiteralPath $dstCodeRoot
    }
    Copy-Item -Recurse -Force -LiteralPath $srcCode -Destination $dstCodeRoot
} else {
    Write-Warning "Code directory not found: $srcCode"
}

if ($srcPictures) {
    Write-Host "[COPY] pictures -> figures/pictures"
    $dstFiguresRoot = Join-Path $dstFigures "pictures"
    if (Test-Path -LiteralPath $dstFiguresRoot) {
        Remove-Item -Recurse -Force -LiteralPath $dstFiguresRoot
    }
    Copy-Item -Recurse -Force -LiteralPath $srcPictures -Destination $dstFiguresRoot
} else {
    Write-Warning "Pictures directory not found: $srcPictures"
}

$pdfCandidates = @()
if ($srcLatexDir) {
    $pdfCandidates += @(
        (Join-Path $srcLatexDir "draft.pdf"),
        (Join-Path $srcLatexDir "main.pdf")
    )
    $pdfCandidates += @(Get-ChildItem -LiteralPath $srcLatexDir -Filter "*.pdf" -File -Recurse -ErrorAction SilentlyContinue | Select-Object -ExpandProperty FullName)
}

$copiedPdf = $false
foreach ($pdf in $pdfCandidates) {
    if (Test-Path -LiteralPath $pdf) {
        Write-Host "[COPY] $(Split-Path $pdf -Leaf) -> manuscript/"
        Copy-Item -Force -LiteralPath $pdf -Destination (Join-Path $dstManuscript (Split-Path $pdf -Leaf))
        $copiedPdf = $true
    }
}

if (-not $copiedPdf) {
    Write-Warning "No manuscript PDF found in: $srcLatexDir"
}

Write-Host "[DONE] Release collection finished."
