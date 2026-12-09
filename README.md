# Yet Another Non-uniform Fourier Transform (YANUFFT)




## Goals 
There are some great NUFFT packages for MRI image reconstruction, namely:

* [torchkbnufft](https://github.com/mmuckley/torchkbnufft) (Pythonic PyTorch NUFFT)
* [TF KB-NUFFT](https://github.com/zaccharieramzi/tfkbnufft) (KB-NUFFT for TensorFlow)
* [SigPy](https://github.com/mikgroup/sigpy) (for Numpy arrays, Numba (for CPU) and CuPy (for GPU) backends)
* [FINUFFT](https://github.com/flatironinstitute/finufft) (for MATLAB, Python, Julia, C, etc., very efficient)
* [NFFT](https://github.com/NFFT/nfft) (for Julia)
* [PyNUFFT](https://github.com/jyhmiinlin/pynufft) (for Numpy, also has PyCUDA/PyOpenCL backends)

While these are great and often useful packages, they make some tradeoff for performance (especially on CPU) and/or require complex libraries (e.g. cupy). The goals of `yanufft` were to:

1. Full support and integration into `PyTorch` including `torch.autograd` for auto differentiating through neural networks. Including the coordinates!  
1. Allow high performance on GPU and CPU. This is achieved using OpenMP accelerated C++ code and directly written Cuda kernels for gridding/interpolation options. The kernels are compiled at runtime (see Installation).
1. Minimize memory usage for large 3D problems.
1. Support sensitivity maps for SENSE operators.  

## Installation

```bash
pip install -e .
```

Installation is pure Python. The C++/CUDA kernels are compiled the first time `yanufft` is imported, using `torch.utils.cpp_extension.load`, and cached under `~/.cache/torch_extensions`. Later imports reuse the cached build, and editing a source file triggers a rebuild. You need a host C++ compiler with OpenMP and `ninja`. For GPU support you also need `nvcc` (`CUDA_HOME`).

Environment variables:

* `USE_CUDA=0`: build the CPU-only library
* `DEBUG=1`: build with `-O0 -g`
* `YANUFFT_VERBOSE=1`: show compiler output
* `YANUFFT_BUILD_DIR` (or `TORCH_EXTENSIONS_DIR`): where build artifacts go

## Usage





## Benchmarking

Some simple benchmarking from [benchmark.py](benchmark.py) from early code versions (no toplitz, no coil batching). The gains are particularly evident for CPU versions but CUDA gains are also evident (~4-8x). 

![Benchmark Results](images/BENCHMARK.png)