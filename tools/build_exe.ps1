<#
 One-command clean build of the one-folder Windows app:  dist\VoxMIDI\VoxMIDI.exe

   powershell -ExecutionPolicy Bypass -File tools\build_exe.ps1 [-NoClean] [-SkipSelfCheck]

 Everything stays on D: (work files in build\, output in dist\, PyInstaller + pip caches on D:).
 Needs PyInstaller in the project venv:  pip install -e .[build]   (or: uv pip install pyinstaller)
#>
param([switch]$NoClean, [switch]$SkipSelfCheck)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "venv python not found: $py" }

$env:PYTHONIOENCODING = "utf-8"                     # Thai (cp874) console would choke on non-ASCII output
$env:PYINSTALLER_CONFIG_DIR = Join-Path $root "build\pyinstaller_cache"

& $py -c "import PyInstaller" 2>$null
if ($LASTEXITCODE -ne 0) { throw "PyInstaller is not installed in .venv (pip install -e .[build])" }

$work = Join-Path $root "build\pyinstaller"
$dist = Join-Path $root "dist"
if (-not $NoClean) {
    foreach ($d in @($work, $dist)) { if (Test-Path $d) { Remove-Item -Recurse -Force $d } }
}
New-Item -ItemType Directory -Force -Path $env:PYINSTALLER_CONFIG_DIR | Out-Null

$sw = [Diagnostics.Stopwatch]::StartNew()
& $py -m PyInstaller --noconfirm --workpath $work --distpath $dist (Join-Path $root "packaging\voxmidi.spec")
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed ($LASTEXITCODE)" }

$exe = Join-Path $dist "VoxMIDI\VoxMIDI.exe"
if (-not (Test-Path $exe)) { throw "build finished but $exe is missing" }
$bytes = (Get-ChildItem (Join-Path $dist "VoxMIDI") -Recurse -File | Measure-Object Length -Sum).Sum
$files = (Get-ChildItem (Join-Path $dist "VoxMIDI") -Recurse -File).Count
"Built {0} in {1:n0} s: {2:n1} MiB in {3} files" -f $exe, $sw.Elapsed.TotalSeconds, ($bytes / 1MB), $files

if (-not $SkipSelfCheck) {
    # a windowed exe cannot print; --self-check writes %LOCALAPPDATA%\VoxMIDI\logs\self-check.txt
    $report = Join-Path $env:LOCALAPPDATA "VoxMIDI\logs\self-check.txt"
    if (Test-Path $report) { Remove-Item $report }
    $p = Start-Process -FilePath $exe -ArgumentList "--self-check" -PassThru -Wait
    if (Test-Path $report) { Get-Content $report }
    if ($p.ExitCode -ne 0) { throw "frozen self-check failed (exit $($p.ExitCode))" }
    "Frozen self-check passed."
}
