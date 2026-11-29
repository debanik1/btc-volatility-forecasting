[CmdletBinding()]
param(
    [ValidatePattern('^[A-Za-z0-9_.-]+$')]
    [string]$Name = 'btc-volatility-forecasting',
    [ValidateSet('private','public')]
    [string]$Visibility = 'private'
)
$ErrorActionPreference = 'Stop'
$taskRepo = Split-Path $PSScriptRoot -Parent
$taskManifestPath = Join-Path $taskRepo 'release_manifest.json'
if (-not (Test-Path -LiteralPath $taskManifestPath -PathType Leaf)) {
    throw 'release_manifest.json is missing; use the complete prepared package.'
}
$taskGit = Get-Command git -ErrorAction SilentlyContinue
$taskGH = Get-Command gh -ErrorAction SilentlyContinue
if (-not $taskGit -or -not $taskGH) {
    throw 'Install Git for Windows (https://git-scm.com/downloads/win) and GitHub CLI (https://cli.github.com/), reopen PowerShell, then rerun this script.'
}
& $taskGit.Source --version
if ($LASTEXITCODE -ne 0) { throw 'Git could not run in this PowerShell session.' }
& $taskGH.Source auth status
if ($LASTEXITCODE -ne 0) {
    & $taskGH.Source auth login --hostname github.com --git-protocol https --web --scopes workflow
    if ($LASTEXITCODE -ne 0) { throw 'GitHub sign-in did not complete.' }
}
$taskUserOutput = & $taskGH.Source api user
if ($LASTEXITCODE -ne 0) { throw 'Could not identify the signed-in GitHub account.' }
$taskUser = ($taskUserOutput -join [Environment]::NewLine) | ConvertFrom-Json
$taskRemote = ([string]$taskUser.login) + '/' + $Name
$taskExists = $false
try {
    $taskExistingOutput = & $taskGH.Source repo view $taskRemote --json nameWithOwner 2>$null
    $taskExists = ($LASTEXITCODE -eq 0)
} catch { $taskExists = $false }
if ($taskExists) {
    throw "Repository already exists: $taskRemote. This publisher creates a new repository and does not overwrite an existing one."
}
& $taskGH.Source auth refresh --hostname github.com --scopes workflow
if ($LASTEXITCODE -ne 0) {
    throw 'GitHub authorization for uploading the checks workflow did not complete. Review GitHub CLI authentication, then rerun.'
}
$taskManifest = Get-Content -LiteralPath $taskManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
$taskStage = Join-Path (Split-Path $taskRepo -Parent) ('published_git_' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffffffZ'))
[IO.Directory]::CreateDirectory($taskStage) | Out-Null
foreach ($taskFile in $taskManifest.files) {
    $taskRelative = ([string]$taskFile.path).Replace('/', [IO.Path]::DirectorySeparatorChar)
    $taskInput = [IO.Path]::GetFullPath((Join-Path $taskRepo $taskRelative))
    $taskPrefix = [IO.Path]::GetFullPath($taskRepo).TrimEnd('\') + '\'
    if (-not $taskInput.StartsWith($taskPrefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw 'The release manifest contains a path outside the prepared repository.'
    }
    $taskHash = (Get-FileHash -LiteralPath $taskInput -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($taskHash -ne $taskFile.sha256) { throw "Prepared file changed: $taskRelative. Review changes before making a new release package." }
    $taskTarget = Join-Path $taskStage $taskRelative
    [IO.Directory]::CreateDirectory((Split-Path $taskTarget -Parent)) | Out-Null
    Copy-Item -LiteralPath $taskInput -Destination $taskTarget
}
Copy-Item -LiteralPath $taskManifestPath -Destination (Join-Path $taskStage 'release_manifest.json')
& $taskGit.Source -C $taskStage init --initial-branch main
if ($LASTEXITCODE -ne 0) { throw 'Could not initialize the separate publication checkout.' }
& $taskGit.Source -C $taskStage config user.name ([string]$taskUser.login)
if ($LASTEXITCODE -ne 0) { throw 'Could not configure local commit author.' }
$taskEmail = ([string]$taskUser.id) + '+' + ([string]$taskUser.login) + '@users.noreply.github.com'
& $taskGit.Source -C $taskStage config user.email $taskEmail
if ($LASTEXITCODE -ne 0) { throw 'Could not configure the local commit email.' }
& $taskGit.Source -C $taskStage add -- .
if ($LASTEXITCODE -ne 0) { throw 'Could not stage the prepared repository files.' }
& $taskGit.Source -C $taskStage commit -m 'Add audited BTC volatility forecasting study and reproduction workflow'
if ($LASTEXITCODE -ne 0) { throw 'Could not create the initial local commit.' }
& $taskGH.Source auth setup-git --hostname github.com
if ($LASTEXITCODE -ne 0) { throw 'Could not configure authenticated GitHub pushing.' }
$taskVisibilityFlag = '--' + $Visibility
& $taskGH.Source repo create $taskRemote $taskVisibilityFlag --description 'Walk-forward BTC volatility forecasts, matched intraday controls, and stress-day audits.' --source $taskStage --remote origin --push
if ($LASTEXITCODE -ne 0) {
    throw "Publication did not finish. Inspect https://github.com/$taskRemote and the retained checkout at $taskStage before retrying."
}
Write-Output ('PUBLISHED: https://github.com/' + $taskRemote)
Write-Output ('VISIBILITY: ' + $Visibility)
Write-Output ('PUBLICATION_CHECKOUT: ' + $taskStage)
