"""
PyTorch Security Update Script

This script helps upgrade PyTorch to fix CVE-2025-32434 security vulnerability
"""
import subprocess
import sys

def check_pytorch_version():
    """Check current PyTorch version"""
    try:
        import torch
        version = torch.__version__
        print(f"🔍 Current PyTorch version: {version}")
        
        # Parse version
        major, minor = map(int, version.split('.')[:2])
        
        if major < 2 or (major == 2 and minor < 6):
            print("❌ PyTorch version has security vulnerabilities (CVE-2025-32434)")
            print("⚠️  Recommendation: Upgrade to PyTorch 2.6+")
            return False
        else:
            print("✅ PyTorch version is secure")
            return True
            
    except ImportError:
        print("❌ PyTorch not installed")
        return False
    except Exception as e:
        print(f"❌ Error checking PyTorch: {e}")
        return False

def upgrade_pytorch():
    """Upgrade PyTorch to latest secure version"""
    print("\n🔧 UPGRADING PYTORCH")
    print("=" * 40)
    
    # Detect CUDA version
    try:
        import torch
        if torch.cuda.is_available():
            print("🎮 CUDA detected - installing GPU version")
            cuda_version = "cu118"  # Common CUDA version
        else:
            print("💻 No CUDA - installing CPU version")
            cuda_version = "cpu"
    except:
        print("🤔 Cannot detect CUDA - defaulting to CPU version")
        cuda_version = "cpu"
    
    # Upgrade command
    if cuda_version == "cpu":
        cmd = [sys.executable, "-m", "pip", "install", "--upgrade", "torch", "torchvision", "torchaudio"]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "--upgrade", "torch", "torchvision", "torchaudio", 
               "--index-url", "https://download.pytorch.org/whl/cu118"]
    
    print(f"🚀 Running: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print("✅ PyTorch upgrade completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Upgrade failed: {e}")
        print("💡 Try manual upgrade:")
        print(f"   pip install --upgrade {' '.join(cmd[4:])}")
        return False

def main():
    print("🔒 PYTORCH SECURITY UPDATE")
    print("=" * 50)
    
    # Check current version
    is_secure = check_pytorch_version()
    
    if not is_secure:
        print("\n💡 SECURITY ISSUE DETECTED")
        print("CVE-2025-32434: Vulnerability in torch.load function")
        print("Solution: Upgrade to PyTorch 2.6+ or use safetensors")
        
        upgrade_choice = input("\n🤔 Upgrade PyTorch now? (y/n): ").lower().strip()
        
        if upgrade_choice in ['y', 'yes']:
            success = upgrade_pytorch()
            if success:
                print("\n🎉 Upgrade completed! Please restart your application.")
            else:
                print("\n❌ Upgrade failed. Manual intervention required.")
        else:
            print("\n⚠️  Continuing with current version (may have security risks)")
            print("💡 Alternative: Ensure all models use safetensors format")
    
    print("\n🔒 Security check complete!")

if __name__ == "__main__":
    main()