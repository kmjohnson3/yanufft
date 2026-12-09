"""Runtime (JIT) compilation of the yanufft C++/CUDA operators.

The kernels are compiled with ``torch.utils.cpp_extension.load`` the first time
``yanufft`` is imported and cached (by default under ``~/.cache/torch_extensions``).
Subsequent imports reuse the cached library; editing a source file triggers a rebuild.

Environment variables:
    USE_CUDA=0            build the CPU-only library even if CUDA is available
    DEBUG=1               build with -O0 -g
    YANUFFT_VERBOSE=1     print compiler output
    YANUFFT_BUILD_DIR     directory for build artifacts (else TORCH_EXTENSIONS_DIR / torch default)
"""

import glob
import os

import torch
from torch.utils.cpp_extension import CUDA_HOME, load

_LOADED = False

_CSRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc")


def _use_cuda() -> bool:
    return (
        os.getenv("USE_CUDA", "1") != "0"
        and torch.cuda.is_available()
        and CUDA_HOME is not None
    )


def load_extension(verbose: bool = None) -> None:
    """Compile (if needed) and load the yanufft native operators into ``torch.ops.yanufft``."""
    global _LOADED
    if _LOADED:
        return

    if verbose is None:
        verbose = os.getenv("YANUFFT_VERBOSE", "0") == "1"
    debug_mode = os.getenv("DEBUG", "0") == "1"
    use_cuda = _use_cuda()

    sources = sorted(glob.glob(os.path.join(_CSRC_DIR, "*.cpp")))
    if use_cuda:
        sources += sorted(glob.glob(os.path.join(_CSRC_DIR, "cuda", "*.cu")))

    opt = ["-O0", "-g"] if debug_mode else ["-O3"]
    name = "yanufft_cuda" if use_cuda else "yanufft_cpu"
    if debug_mode:
        name += "_debug"

    build_directory = os.getenv("YANUFFT_BUILD_DIR")
    if build_directory:
        build_directory = os.path.join(build_directory, name)
        os.makedirs(build_directory, exist_ok=True)

    load(
        name=name,
        sources=sources,
        extra_cflags=opt + ["-fopenmp"],
        extra_ldflags=["-fopenmp"] + (["-g"] if debug_mode else []),
        extra_cuda_cflags=opt if use_cuda else None,
        with_cuda=use_cuda,
        build_directory=build_directory,
        is_python_module=False,
        verbose=verbose,
    )
    _LOADED = True
