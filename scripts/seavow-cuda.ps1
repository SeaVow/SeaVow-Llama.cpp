# Windows x64 Release build. Run in a child PowerShell so vcvars stays local.
param(
    [ValidatePattern('^(auto|[0-9]{2,3})$')][string]$Arch = 'auto',
    [ValidateRange(1,128)][int]$Jobs = 4,
    [string]$Build = 'build',
    [switch]$Probes,
    [switch]$ConfigureOnly
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (![IO.Path]::IsPathRooted($Build)) { $Build = Join-Path $root $Build }
$Build = [IO.Path]::GetFullPath($Build)

function Find-VcVars {
    if ($env:SEAVOW_VCVARS) { return (Resolve-Path -LiteralPath $env:SEAVOW_VCVARS).Path }
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $installs = @($env:VSINSTALLDIR)
    if (Test-Path -LiteralPath $vswhere) {
        $installs += & $vswhere -latest -prerelease -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    }
    foreach ($vs in $installs) {
        if ($vs -and (Test-Path -LiteralPath "$vs\VC\Auxiliary\Build\vcvars64.bat")) {
            return "$vs\VC\Auxiliary\Build\vcvars64.bat"
        }
    }
    # Also handle installations that are missing from the VS Installer inventory.
    foreach ($drive in [IO.DriveInfo]::GetDrives()) {
        if ($drive.DriveType -ne 'Fixed' -or !$drive.IsReady) { continue }
        $pattern = "$($drive.Name)Program Files\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat"
        $hits = @(Resolve-Path -Path $pattern -ErrorAction SilentlyContinue | Sort-Object Path -Descending)
        if ($hits.Count) { return $hits[0].Path }
    }
    throw 'Install Visual Studio Desktop development with C++ and the Windows SDK, or set SEAVOW_VCVARS to vcvars64.bat.'
}

if ($env:VSCMD_ARG_TGT_ARCH -ne 'x64' -or !(Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $env:SV_VCVARS = Find-VcVars
    Write-Host "MSVC: $env:SV_VCVARS"
    $vars = & $env:ComSpec /d /c 'call "%SV_VCVARS%" >nul && set'
    if ($LASTEXITCODE) { throw 'Unable to load the Visual Studio x64 environment.' }
    foreach ($line in $vars) {
        if ($line -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1],$matches[2],'Process') }
    }
}
$tools = "$env:VSINSTALLDIR\Common7\IDE\CommonExtensions\Microsoft\CMake"
if (Test-Path -LiteralPath "$tools\Ninja\ninja.exe") { $env:PATH = "$tools\Ninja;$env:PATH" }
if (!(Get-Command cmake.exe -ErrorAction SilentlyContinue)) { $env:PATH = "$tools\CMake\bin;$env:PATH" }
if ($env:CUDA_PATH) { $env:PATH = "$env:CUDA_PATH\bin;$env:CUDA_PATH\bin\x64;$env:PATH" }
foreach ($tool in 'cl','cmake','ninja','nvcc') {
    $app = Get-Command "$tool.exe" -ErrorAction SilentlyContinue
    if (!$app) { throw "Missing $tool.exe. See Windows CUDA setup in README.md." }
    Write-Host "$tool : $($app.Source)"
}
if ($Arch -eq 'auto') {
    if (!(Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue)) { throw 'Use -Arch with a numeric CUDA architecture, e.g. -Arch 120.' }
    $cap = & nvidia-smi.exe -i 0 --query-gpu=compute_cap --format=csv,noheader,nounits
    if ($LASTEXITCODE -or $cap -notmatch '^([0-9]+)\.([0-9])$') { throw 'Cannot detect GPU 0. Specify -Arch, e.g. -Arch 120.' }
    $Arch = $matches[1] + $matches[2]
}
Write-Host "SeaVow Release | CUDA $Arch | $Jobs jobs | $Build"
$options = @('-G','Ninja','-DCMAKE_BUILD_TYPE=Release','-DCMAKE_C_COMPILER=cl','-DCMAKE_CXX_COMPILER=cl',
    '-DBUILD_SHARED_LIBS=ON','-DGGML_CUDA=ON',"-DCMAKE_CUDA_ARCHITECTURES=$Arch",'-DGGML_NATIVE=ON',
    '-DGGML_CCACHE=OFF','-DLLAMA_BUILD_TESTS=OFF','-DLLAMA_BUILD_EXAMPLES=OFF','-DLLAMA_BUILD_TOOLS=ON',
    '-DLLAMA_BUILD_SERVER=ON','-DLLAMA_BUILD_UI=OFF','-DLLAMA_USE_PREBUILT_UI=OFF','-DLLAMA_OPENSSL=OFF')
& cmake.exe -S $root -B $Build @options
if ($LASTEXITCODE) { throw 'CMake configuration failed. For a different toolchain use a fresh -Build directory.' }
if ($ConfigureOnly) { return }

$targets = @('llama-cli','llama-server','llama-bench','llama-perplexity','llama-quantize','llama-imatrix','llama-gguf-split','llama-tokenize')
& cmake.exe --build $Build --parallel $Jobs --target @targets
if ($LASTEXITCODE) { throw 'Engine compilation failed.' }
if ($Probes) { & "$root\_ppl\build-probes.ps1" -Build $Build -Arch $Arch }
$bin = Join-Path $Build 'bin'
foreach ($name in $targets) {
    if (!(Test-Path -LiteralPath "$bin\$name.exe")) { throw "Missing $name.exe" }
}
Write-Host "SeaVow CUDA Release ready: $bin"
