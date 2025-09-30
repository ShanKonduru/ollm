@echo off
echo ========================================================
echo ollm CPU Mode Setup (Python 3.13 Compatibility)
echo ========================================================

echo Your Python version (3.13) doesn't have PyTorch CUDA wheels yet.
echo Installing CPU-only PyTorch and modifying example for CPU mode...

echo.
echo Installing PyTorch CPU version...
pip install torch torchvision torchaudio

echo.
echo Applying Windows patches...
python patch_windows.py

echo.
echo Creating CPU-compatible example...
python create_cpu_example.py

echo.
echo ========================================================
echo Running CPU example (will be slower but should work)...
echo ========================================================
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python example_cpu.py

echo.
echo ========================================================
echo To use GPU acceleration, you would need to:
echo 1. Use Python 3.11 or 3.12 instead of 3.13
echo 2. Or wait for PyTorch CUDA wheels for Python 3.13
echo ========================================================
pause