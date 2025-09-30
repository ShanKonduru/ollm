@echo off
echo 🔧 Fixing OLLM Warnings for Windows...

REM Check common CUDA installation paths
for %%v in (v12.9 v12.8 v12.7 v12.6 v12.5 v12.4 v12.3 v12.2 v12.1 v12.0 v11.8 v11.7) do (
    if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\%%v" (
        setx CUDA_PATH "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\%%v"
        echo ✅ CUDA_PATH set to %%v
        goto cuda_found
    )
)

REM Check if CUDA is already in PATH
where nvcc >nul 2>&1
if %errorlevel%==0 (
    for /f "tokens=*" %%i in ('where nvcc') do (
        for %%j in ("%%i\..") do (
            setx CUDA_PATH "%%~fj"
            echo ✅ CUDA_PATH set from nvcc location
            goto cuda_found
        )
    )
)

echo ⚠️  CUDA installation not found. This is normal for CPU-only mode.

:cuda_found

REM Set environment variable to suppress some warnings
setx CUPY_SUPPRESS_WARNINGS 1

echo.
echo 📋 Summary of warnings addressed:
echo   1. ✅ CUDA_PATH environment variable configured (if CUDA found)
echo   2. ✅ torch_dtype deprecation warnings fixed in code  
echo   3. ✅ Spam "fallback file loading" messages reduced to one warning
echo   4. ⚠️  kvikio warning is expected and normal for CPU mode
echo.
echo 🔄 Please restart your terminal for environment changes to take effect.
echo.
pause