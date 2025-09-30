# Windows-compatible inference patch
# This file modifies the inference.py to handle missing flash-attn gracefully
# and sets up CUDA environment

import os
import shutil

def setup_cuda_environment():
    """Set up CUDA environment variables for Windows"""
    # Try to detect CUDA installation
    possible_cuda_paths = [
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.2",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.7",
    ]
    
    cuda_path = None
    for path in possible_cuda_paths:
        if os.path.exists(path):
            cuda_path = path
            break
    
    if cuda_path:
        os.environ['CUDA_PATH'] = cuda_path
        print(f"Set CUDA_PATH to: {cuda_path}")
        return True
    else:
        print("WARNING: CUDA installation not found in standard locations")
        print("You may need to set CUDA_PATH manually if you encounter CUDA errors")
        return False

def patch_inference_for_windows():
    """Patch inference.py to handle missing flash-attn"""
    inference_file = "src/ollm/inference.py"
    backup_file = "src/ollm/inference.py.backup"
    
    # Create backup if it doesn't exist
    if not os.path.exists(backup_file):
        shutil.copy2(inference_file, backup_file)
        print(f"Created backup: {backup_file}")
    
    # Read the current file
    with open(inference_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Check if flash-attn is available
    try:
        import flash_attn
        attn_implementation = '"flash_attention_2"'
        print("flash-attn detected, using flash_attention_2")
    except ImportError:
        attn_implementation = '"eager"'
        print("flash-attn not available, falling back to eager attention")
    
    # Replace the hardcoded flash_attention_2 with our dynamic choice
    content = content.replace(
        'attn_implementation="flash_attention_2"',
        f'attn_implementation={attn_implementation}'
    )
    
    # Write the patched file
    with open(inference_file, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"Patched {inference_file} for Windows compatibility")

def patch_gds_loader_for_windows():
    """Patch gds_loader.py to handle missing kvikio"""
    gds_file = "src/ollm/gds_loader.py"
    backup_file = "src/ollm/gds_loader.py.backup"
    
    # Create backup if it doesn't exist
    if not os.path.exists(backup_file):
        shutil.copy2(gds_file, backup_file)
        print(f"Created backup: {backup_file}")
    
    # Read the current file
    with open(gds_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Check if already patched
    if "try:" in content and "import kvikio" in content:
        print("gds_loader.py already patched for Windows")
        return
    
    # Replace the kvikio import with a try/except block
    old_import = "import kvikio"
    new_import = """try:
    import kvikio
    KVIKIO_AVAILABLE = True
except ImportError:
    print("WARNING: kvikio not available - some GPU I/O optimizations disabled")
    kvikio = None
    KVIKIO_AVAILABLE = False"""
    
    if old_import in content:
        content = content.replace(old_import, new_import)
        
        # Write the patched file
        with open(gds_file, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print(f"Patched {gds_file} to make kvikio optional")
    else:
        print("kvikio import not found in expected format")

if __name__ == "__main__":
    setup_cuda_environment()
    patch_inference_for_windows()
    patch_gds_loader_for_windows()
    print("Windows compatibility patches applied successfully!")