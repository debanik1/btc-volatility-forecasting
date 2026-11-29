[CmdletBinding()]
param(
    [string]$ProjectRoot = 'H:\My Drive\Project with Lee',
    [string]$EndDate = '2026-10-31',
    [ValidateSet('data','audit','baselines','review','counts','timing','intraday','stress')]
    [string]$Through = 'stress',
    [string]$PythonExe = '',
    [string]$Resume = '',
    [switch]$ChecksOnly
)
$ErrorActionPreference = 'Stop'
$taskRepo = Split-Path $PSScriptRoot -Parent
if (-not $PythonExe) {
    $taskCommand = Get-Command py -ErrorAction SilentlyContinue
    if ($taskCommand) {
        $PythonExe = (& $taskCommand.Source -3 -c 'import sys; print(sys.executable)' | Select-Object -Last 1)
    } else {
        $taskCommand = Get-Command python -ErrorAction SilentlyContinue
        if ($taskCommand) { $PythonExe = $taskCommand.Source }
    }
}
if (-not $PythonExe) { throw 'Python 3.10+ is required; supply -PythonExe if needed.' }
$PythonExe = ([string]$PythonExe).Trim()
& $PythonExe -c 'import sys; assert sys.version_info >= (3,10)'
if ($LASTEXITCODE -ne 0) { throw 'Python 3.10+ is required.' }
$taskEnv = Join-Path $env:LOCALAPPDATA 'LeePilotRuntime\GitHubBTCForecasting'
$taskPython = Join-Path $taskEnv 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $taskPython)) {
    & $PythonExe -m venv $taskEnv
    if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed.' }
}
$taskRequirements = if ($ChecksOnly) { 'requirements-test.txt' } else { 'requirements.txt' }
& $taskPython -m pip install --disable-pip-version-check -r (Join-Path $taskRepo $taskRequirements)
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
if ($ChecksOnly) {
    Push-Location $taskRepo
    try {
        & $taskPython -m unittest discover -s tests -v
        if ($LASTEXITCODE -ne 0) { throw 'Numerical checks failed.' }
        & $taskPython (Join-Path $PSScriptRoot 'summarize_results.py') --check
        if ($LASTEXITCODE -ne 0) { throw 'Reported-results validation failed.' }
    } finally { Pop-Location }
} else {
    $taskArgs = @((Join-Path $PSScriptRoot 'run_pipeline.py'), '--root', $ProjectRoot, '--end', $EndDate, '--through', $Through)
    if ($Resume) { $taskArgs += @('--resume', $Resume) }
    & $taskPython @taskArgs
    if ($LASTEXITCODE -ne 0) { throw 'Pipeline failed; inspect the printed session file and run logs.' }
}
