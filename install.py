import subprocess, sys

# Detect existing torch install
try:
    import torch
    torch_version = torch.__version__.split("+")[0]  # e.g. "2.3.1"
    cuda_version = torch.version.cuda               # e.g. "12.1" or None
except ImportError:
    print("PyTorch not found on system. Install it first.")
    sys.exit(1)

if cuda_version:
    cu_tag = "cu" + cuda_version.replace(".", "")   # e.g. "cu121"
    index_url = f"https://download.pytorch.org/whl/{cu_tag}"
    torch_spec = f"torch=={torch_version}+{cu_tag}"
else:
    index_url = "https://download.pytorch.org/whl/cpu"
    torch_spec = f"torch=={torch_version}+cpu"

print(f"Installing {torch_spec} from {index_url}")
subprocess.check_call([
    sys.executable, "-m", "pip", "install",
    torch_spec,
    "--index-url", index_url,
])

# Now install the rest of the project
subprocess.check_call([sys.executable, "-m", "pip", "install", "-e", ".", "--no-build-isolation"])