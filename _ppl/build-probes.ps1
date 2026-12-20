param([string]$Build = 'build', [string]$Arch = '120')
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$buildDir = (Resolve-Path -LiteralPath $Build).Path
$bin = Join-Path $buildDir 'bin'
$ggml = Join-Path $buildDir 'ggml/src'
$base = Join-Path $ggml 'ggml-base.lib'
$cuda = Join-Path $ggml 'ggml-cuda/ggml-cuda.lib'
$libs = @((Join-Path $buildDir 'src/llama.lib'), (Join-Path $ggml 'ggml.lib'), $base)
foreach ($file in ($libs + $cuda)) {
    if (!(Test-Path -LiteralPath $file)) { throw "Build the CUDA engine with Ninja first: $file" }
}
foreach ($name in 'moe_gqa_check','moe_ap_bytes') {
    & cl /nologo /std:c++17 /O2 /EHsc /MD "/I$root/ggml/include" "$PSScriptRoot/$name.cpp" $base $cuda "/Fo$bin/$name.obj" "/Fe$bin/$name.exe"
    if ($LASTEXITCODE) { throw "cl failed: $name" }
}
foreach ($name in 'moe_decode_check','moe_split','moe_tail') {
    $flags = @('-std=c++17',"-arch=sm_$Arch",'-O3','-Xcompiler=/MD',"-I$root/include","-I$root/ggml/include","-I$root/ggml/src")
    $flags += "$PSScriptRoot/$name.cu"
    if ($name -eq 'moe_decode_check') { $flags += @('-use_fast_math','-extended-lambda') }
    else { $flags += $libs }
    & nvcc @flags -o "$bin/$name.exe"
    if ($LASTEXITCODE) { throw "nvcc failed: $name" }
}
