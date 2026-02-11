"""
GPU Setup Fix for PyTorch + CUDA
Installs CUDA-enabled PyTorch for your RTX 5050
"""

print("=" * 70)
print("PYTORCH CUDA INSTALLATION GUIDE")
print("=" * 70)

print("\n🔍 Checking current PyTorch installation...")
try:
    import torch
    print(f"   PyTorch version: {torch.__version__}")
    print(f"   CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   CUDA version: {torch.version.cuda}")
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("   ❌ CUDA NOT available (CPU-only PyTorch installed)")
except ImportError:
    print("   ❌ PyTorch not installed")

print("\n" + "=" * 70)
print("SOLUTION: Install CUDA-enabled PyTorch")
print("=" * 70)

print("""
Your RTX 5050 laptop has a CUDA-capable GPU, but PyTorch is using CPU-only version.

📋 STEP-BY-STEP FIX:

1️⃣  Uninstall current PyTorch:
   
   pip uninstall torch torchvision torchaudio -y

2️⃣  Install CUDA-enabled PyTorch:

   For CUDA 12.1 (recommended for RTX 50-series):
   
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

   Alternative - For CUDA 11.8:
   
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

3️⃣  Verify installation:
   
   python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"

4️⃣  Re-run training:
   
   python train.py

⏱️  Installation time: ~5 minutes (downloading ~2GB)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

🔧 QUICK COPY-PASTE (Run in PowerShell):

# Uninstall CPU PyTorch
pip uninstall torch torchvision torchaudio -y

# Install GPU PyTorch (CUDA 12.1)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Verify
python -c "import torch; print('CUDA:', torch.cuda.is_available())"

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

💡 IMPORTANT NOTES:

- RTX 50-series laptops need CUDA 12.x
- Make sure NVIDIA drivers are up to date (GeForce Experience)
- If CUDA 12.1 doesn't work, try CUDA 11.8
- Installation requires ~2-3GB download

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

⚡ ALTERNATIVE: Train on CPU (SLOW - NOT RECOMMENDED)

If you want to start training immediately on CPU (will take 10-20x longer):

The script has been updated to auto-detect and will work on CPU, but:
- Training time: 10-30 hours instead of 1-3 hours
- Inference: 5-10 FPS instead of 100+ FPS

Just run: python train.py

But seriously, install CUDA PyTorch first! 😄

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")

print("\n✅ After installing CUDA PyTorch, run:")
print("   python train.py")
print("\nExpected output:")
print("   Device: cuda")
print("   GPU: NVIDIA GeForce RTX 5050 Laptop GPU")
print("\n" + "=" * 70)