@echo off
setlocal
pushd "%~dp0" || exit /b 1
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File ".\scripts\seavow-cuda.ps1" %*
set "rc=%errorlevel%"
popd
if not "%rc%"=="0" echo SeaVow CUDA build failed. See the error above.
if "%~1"=="" pause
exit /b %rc%
