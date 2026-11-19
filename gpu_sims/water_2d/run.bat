@echo off
setlocal
cmake -S "%~dp0." -B "%~dp0build" -DCMAKE_BUILD_TYPE=Release
if errorlevel 1 exit /b 1
cmake --build "%~dp0build" --config Release --parallel
if errorlevel 1 exit /b 1
if exist "%~dp0build\Release\mpm_water.exe" (
    "%~dp0build\Release\mpm_water.exe" %*
) else (
    "%~dp0build\mpm_water.exe" %*
)
exit /b %errorlevel%
