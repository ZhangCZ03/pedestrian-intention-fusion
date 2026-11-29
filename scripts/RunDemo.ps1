param([string]$Video = '0085', [string]$Videos = '')
$RepoRoot = Split-Path $PSScriptRoot -Parent
$PythonPath = Join-Path $RepoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $PythonPath)) {
    $ExistingEnvironment = Join-Path (Split-Path (Split-Path $RepoRoot -Parent) -Parent) '.venv-scene\Scripts\python.exe'
    if (Test-Path -LiteralPath $ExistingEnvironment) {
        $PythonPath = $ExistingEnvironment
    } else {
        $PythonPath = 'python'
    }
}
$DemoArguments = @((Join-Path $RepoRoot 'manage.py'), 'demo', '--video', $Video)
if ($Videos) { $DemoArguments += @('--videos', $Videos) }
& $PythonPath @DemoArguments
if ($LASTEXITCODE -ne 0) { throw 'See docs/RUN.md for setup and source-video paths.' }
