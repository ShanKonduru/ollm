# OLLM Windows Setup Guide

This repository has been configured to work on Windows with Python 3.13.

## Working Files

### Main Scripts
- `example_cpu.py` - Working CPU-only example (recommended for Windows)
- `example.py` - Original example (may require CUDA PyTorch)
- `setup_cpu_mode.bat` - Complete setup script for Windows CPU mode

### Utilities
- `patch_windows.py` - Windows compatibility patches for ollm library
- `run_example.bash` - Original bash script (for reference)

### Core Library
- `src/ollm/` - Modified ollm library with Windows compatibility patches
  - Applied eager attention fallback (no flash-attn dependency)
  - Applied CPU fallback for kvikio GDS loading
  - Fixed device handling for CPU-only mode

## Quick Start

1. **Setup Environment:**
   ```batch
   setup_cpu_mode.bat
   ```

2. **Run CPU Example:**
   ```batch
   python example_cpu.py
   ```

## What Was Fixed

- ✅ Flash-attention dependency (fallback to eager attention)
- ✅ Kvikio dependency (fallback to standard file loading)
- ✅ CUDA compatibility (CPU-only mode for Python 3.13)
- ✅ Windows file paths and batch scripts
- ✅ Device handling in GDS loaders

## Performance Notes

- CPU mode is slower than GPU mode but fully functional
- For better performance, consider Python 3.11/3.12 with CUDA PyTorch
- File loading uses fallback methods (slower than kvikio)

## Hardware Tested

- Windows 11
- Python 3.13.7
- NVIDIA RTX 4070 (running in CPU mode)
- PyTorch 2.8.0 (CPU-only)