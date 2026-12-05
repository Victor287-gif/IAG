param(
    [Parameter(Mandatory = $true)][string]$RepositoryUrl,
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
if ($RepositoryUrl -notmatch '^(https://github\.com/|git@github\.com:)[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:\.git)?$') {
    throw 'Use an HTTPS or SSH GitHub repository URL.'
}
Set-Location -LiteralPath $PSScriptRoot
function Run-Git {
    & git @args
    if ($LASTEXITCODE -ne 0) { throw "Git failed (exit $LASTEXITCODE). No force push will be attempted." }
}
& python scripts/check_release.py
if ($LASTEXITCODE -ne 0) { throw 'Release validation failed; upload stopped.' }
& python -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { throw 'Tests failed; upload stopped.' }
if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot '.git'))) {
    Run-Git init -b main
}
# --show-prefix is empty at the repository root. Avoid decoding an absolute
# Unicode path from Git's native output in Windows PowerShell 5.1.
$prefix = & git rev-parse --show-prefix
if ($LASTEXITCODE -ne 0 -or -not [string]::IsNullOrEmpty([string]$prefix)) {
    throw 'The Git repository root must be this release folder.'
}
$branch = & git branch --show-current
if ($branch -ne 'main') { throw 'Expected main branch. Resolve the existing repository state before uploading.' }
if ($CheckOnly) {
    Write-Host 'Release and repository checks passed. No commit or upload was performed.'
    exit 0
}
$remotes = & git remote
if ($LASTEXITCODE -ne 0) { throw 'Could not inspect Git remotes.' }
if ($remotes -contains 'origin') {
    $origin = & git remote get-url origin
    if ($LASTEXITCODE -ne 0) { throw 'Could not inspect origin.' }
    if ($origin -ne $RepositoryUrl) { throw 'Existing origin differs; it has not been changed.' }
} else {
    Run-Git remote add origin $RepositoryUrl
}
Run-Git add --all
& git diff --cached --quiet
if ($LASTEXITCODE -eq 1) {
    Run-Git commit -m 'Release IAG inter, intra and combined inference with benchmark evaluation'
} elseif ($LASTEXITCODE -ne 0) {
    throw 'Could not inspect staged changes.'
}
Run-Git push -u origin main
