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
command = f"{sys.executable} -m pip install {torch_spec} --index-url {index_url}"
print(f"Running command: {command}")
subprocess.check_call(
    command,
    shell=True,
    executable='/bin/bash'
)

# Now install the rest of the project
command = f"{sys.executable} -m pip install -e . --no-build-isolation "
print(f"Running command: {command}")
subprocess.check_call(
    command,
    shell=True,
    executable='/bin/bash'
)