#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <ATen/Operators.h>

#include <torch/all.h>
#include <torch/library.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <vector>

namespace yanufft {

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

// M_PI is not always defined in C++, especially with MSVC
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Set a max width for cached kernels
#ifndef MAX_KERNEL_WIDTH
#define MAX_KERNEL_WIDTH 16
#endif 

// Chop sign (-1)^idx of k-space grid index idx (see apodization_window)
__device__ __forceinline__ float get_chop_sign(int idx) {
    return (idx & 1) ? -1.0f : 1.0f;
}

// Grid index of tap idx on a grid of size n. The DFT is periodic, so taps past the edge
// of the oversampled grid wrap around to the other side.
__host__ __device__ __forceinline__ int wrap_index(int idx, int n) {
    int wrapped = idx % n;
    return wrapped < 0 ? wrapped + n : wrapped;
}

// The grid index after idx, wrapping around at the end of the grid
__host__ __device__ __forceinline__ int next_index(int idx, int n) {
    return idx + 1 == n ? 0 : idx + 1;
}

// Coordinate k moved into [0, n] by whole periods, so that the tap indices of any finite
// coordinate fit in an int. fmodf is exact, so the kernel weights do not change.
__host__ __device__ __forceinline__ float wrap_coordinate(float k, int n) {
    float wrapped = fmodf(k, (float)n);
    return wrapped < 0.0f ? wrapped + n : wrapped;
}

// Kaiser-Bessel kernel evaluation
__host__ __device__ __forceinline__ float kaiser_bessel_kernel_1d(float x, float beta) {
    if (fabs(x) > 1) {
        return 0.0f;
    }

    x = beta * sqrtf(1 - x * x);
    auto t = x / 3.75;
    
    if (x < 3.75f) {
        t = t * t;
        return 1.0f + 
                    t*(3.5156229f +
                    t*(3.0899424f + 
                    t*(1.2067492f + 
                    t*(0.2659732f + 
                    t*(0.0360768f + 
                    t*0.0045813f)))));
    } else {
        float invT = 1.0f / t;

        // Evaluate the polynomial using Horner's Method: 
        // a + u(b + u(c + ...))
        float poly = 0.00392377f;           // t^-8
        poly = -0.01647633f + invT * poly;  // t^-7
        poly =  0.02635537f + invT * poly;  // t^-6
        poly = -0.02057706f + invT * poly;  // t^-5
        poly =  0.00916281f + invT * poly;  // t^-4
        poly = -0.00157565f + invT * poly;  // t^-3
        poly =  0.00225319f + invT * poly;  // t^-2
        poly =  0.01328592f + invT * poly;  // t^-1
        poly =  0.39894228f + invT * poly;  // t^0

        float result = (1.0f / sqrtf(x)) * expf(x) * poly;
        return result;
    }
}


// Gridding Kernel: Spreads non-uniform data to a uniform oversampled grid
template<bool chop>
__global__ void gridding_kernel_2d(
    const torch::PackedTensorAccessor32<float, 2, torch::RestrictPtrTraits> k_coords,
    const torch::PackedTensorAccessor32<c10::complex<float>, 2, torch::RestrictPtrTraits> data,
    torch::PackedTensorAccessor32<c10::complex<float>, 3, torch::RestrictPtrTraits> grid,
    const int N_b, const int N_k, const int Nx, const int Ny, 
    const float half_width_x, const float half_width_y, 
    const float beta, const float kernel_norm) {

    // Get the point and batch
    const int64_t global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_tid >= N_b * N_k) return;
    const int64_t b   = global_tid / N_k;
    const int64_t tid = global_tid % N_k;

    // K-space coordinates
    float ky = k_coords[tid][0];
    float kx = k_coords[tid][1];

    // A point with a non-finite coordinate has no place on the grid
    if( !isfinite(kx) || !isfinite(ky) ) {
        return;
    }
    kx = wrap_coordinate(kx, Nx);
    ky = wrap_coordinate(ky, Ny);

    // Starting point in the oversampled grid
    int x0 = static_cast<int>(ceilf(kx - half_width_x));
    int y0 = static_cast<int>(ceilf(ky - half_width_y));
    
    // Stoping point in the oversampled grid
    int x1 = static_cast<int>(floorf(kx + half_width_x));
    int y1 = static_cast<int>(floorf(ky + half_width_y));

    // Grid index of the first tap on each axis. Taps past the edge of the grid wrap around.
    const int ix0 = wrap_index(x0, Nx);
    const int iy0 = wrap_index(y0, Ny);

    // Cache the kernel for x since it is reused across the y loop
    float cached_kernel_x[MAX_KERNEL_WIDTH+1];
    float cached_kernel_y[MAX_KERNEL_WIDTH+1];
    
    for( int x = x0, ix = ix0; x <= x1; ++x, ix = next_index(ix, Nx) ) {
        cached_kernel_x[x - x0] = kaiser_bessel_kernel_1d(((float)x - kx) / half_width_x, beta);
        if(chop) {
            cached_kernel_x[x - x0] *= get_chop_sign(ix); // Apply chop
        }
    }

    for( int y = y0, iy = iy0; y <= y1; ++y, iy = next_index(iy, Ny) ) {

        cached_kernel_y[y - y0] = kernel_norm * kaiser_bessel_kernel_1d(((float)y - ky) / half_width_y, beta);
        if (chop){
            cached_kernel_y[y - y0] *= get_chop_sign(iy); // Apply chop
        }
    }

    //
    //  Add the point to the grid
    //

    // Data point for this thread
    c10::complex<float> data_val = data[b][tid];

    #pragma unroll
    for( int y = y0, iy = iy0; y <= y1; ++y, iy = next_index(iy, Ny) ) {
        float wy = cached_kernel_y[y - y0];

        for( int x = x0, ix = ix0; x <= x1; ++x, ix = next_index(ix, Nx) ) {
            
            float wx = wy * cached_kernel_x[x - x0]; // Reuse cached kernel value for x

            // ATOMIC ADD: Multiple threads might write to the same grid location
            atomicAdd(reinterpret_cast<float*>(&grid[b][iy][ix]), data_val.real() * wx);
            atomicAdd(reinterpret_cast<float*>(&grid[b][iy][ix]) + 1, data_val.imag() * wx);
        }
    }

    
}

// Gridding Kernel: Spreads non-uniform data to a uniform oversampled grid
template<bool chop>
__global__ void gridding_kernel_3d(
    const torch::PackedTensorAccessor32<float, 2, torch::RestrictPtrTraits> k_coords,
    const torch::PackedTensorAccessor32<c10::complex<float>, 2, torch::RestrictPtrTraits> data,
    torch::PackedTensorAccessor32<c10::complex<float>, 4, torch::RestrictPtrTraits> grid,
    const int N_b, const int N_k, const int Nx, const int Ny, const int Nz,
    const float half_width_x, const float half_width_y, const float half_width_z,
    const float beta, const float kernel_norm) {

    // Get the point and batch
    const int64_t global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_tid >= N_b * N_k) return;
    const int64_t b   = global_tid / N_k;
    const int64_t tid = global_tid % N_k;

    // K-space coordinates
    float kz = k_coords[tid][0];
    float ky = k_coords[tid][1];
    float kx = k_coords[tid][2];

    // A point with a non-finite coordinate has no place on the grid
    if( !isfinite(kx) || !isfinite(ky) || !isfinite(kz) ) {
        return;
    }
    kx = wrap_coordinate(kx, Nx);
    ky = wrap_coordinate(ky, Ny);
    kz = wrap_coordinate(kz, Nz);

    // Starting point in the oversampled grid
    int x0 = static_cast<int>(ceilf(kx - half_width_x));
    int y0 = static_cast<int>(ceilf(ky - half_width_y));
    int z0 = static_cast<int>(ceilf(kz - half_width_z));
    
    // Stoping point in the oversampled grid
    int x1 = static_cast<int>(floorf(kx + half_width_x));
    int y1 = static_cast<int>(floorf(ky + half_width_y));
    int z1 = static_cast<int>(floorf(kz + half_width_z));

    // Grid index of the first tap on each axis. Taps past the edge of the grid wrap around.
    const int ix0 = wrap_index(x0, Nx);
    const int iy0 = wrap_index(y0, Ny);
    const int iz0 = wrap_index(z0, Nz);

    // Cache the kernel value for y and x since they are reused across the z loop
    float cached_kernel_x[MAX_KERNEL_WIDTH+1];
    float cached_kernel_y[MAX_KERNEL_WIDTH+1];
    float cached_kernel_z[MAX_KERNEL_WIDTH+1];

    // Precompute kernel values for x and y dimensions
    for( int y = y0, iy = iy0; y <= y1; ++y, iy = next_index(iy, Ny) ) {
        cached_kernel_y[y - y0] = kaiser_bessel_kernel_1d(((float)y - ky) / half_width_y, beta);
        if(chop) {
            cached_kernel_y[y - y0] *= get_chop_sign(iy); // Apply chop
        }
    }

    for( int x = x0, ix = ix0; x <= x1; ++x, ix = next_index(ix, Nx) ) {
        cached_kernel_x[x - x0] =  kaiser_bessel_kernel_1d(((float)x - kx) / half_width_x, beta);
        if(chop) {
            cached_kernel_x[x - x0] *= get_chop_sign(ix); // Apply chop
        }
    }

    for( int z = z0, iz = iz0; z <= z1; ++z, iz = next_index(iz, Nz) ) {
        cached_kernel_z[z - z0]  = kernel_norm * kaiser_bessel_kernel_1d( ((float)z - kz) / half_width_z, beta);
        if (chop){
            cached_kernel_z[z - z0] *= get_chop_sign(iz); // Apply chop
        }
    }


    // Data point for this thread
    c10::complex<float> data_val = data[b][tid];

    //
    //  Add the point to the grid
    // 
    #pragma unroll
    for( int z = z0, iz = iz0; z <= z1; ++z, iz = next_index(iz, Nz) ) {
        float wz = cached_kernel_z[z - z0];
        
        for( int y = y0, iy = iy0; y <= y1; ++y, iy = next_index(iy, Ny) ) {
            float wy = wz * cached_kernel_y[y - y0]; // Reuse cached kernel value for y
            
            for( int x = x0, ix = ix0; x <= x1; ++x, ix = next_index(ix, Nx) ) {
                float wx = wy * cached_kernel_x[x - x0]; // Reuse cached kernel value for x

                // ATOMIC ADD: Multiple threads might write to the same grid location
                atomicAdd(reinterpret_cast<float*>(&grid[b][iz][iy][ix]), data_val.real() * wx);
                atomicAdd(reinterpret_cast<float*>(&grid[b][iz][iy][ix]) + 1, data_val.imag() * wx);
            }
        }
    }
    
}


// Gridding Kernel: Spreads non-uniform data to a uniform oversampled grid
template<bool chop>
__global__ void interpolation_kernel_2d(
    const torch::PackedTensorAccessor32<float, 2, torch::RestrictPtrTraits> k_coords,
    torch::PackedTensorAccessor32<c10::complex<float>, 2, torch::RestrictPtrTraits> data,
    const torch::PackedTensorAccessor32<c10::complex<float>, 3, torch::RestrictPtrTraits> grid,
    const int N_b, const int N_k, const int Nx, const int Ny,
    const float half_width_x, const float half_width_y,
    const float beta, const float kernel_norm) {

    // Get the point and batch
    const int64_t global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_tid >= N_b * N_k) return;
    const int64_t b   = global_tid / N_k;
    const int64_t tid = global_tid % N_k;

    // K-space coordinates
    float ky = k_coords[tid][0];
    float kx = k_coords[tid][1];

    // A point with a non-finite coordinate has no place on the grid
    if( !isfinite(kx) || !isfinite(ky) ) {
        return;
    }
    kx = wrap_coordinate(kx, Nx);
    ky = wrap_coordinate(ky, Ny);

    // Starting point in the oversampled grid
    int x0 = static_cast<int>(ceilf(kx - half_width_x));
    int y0 = static_cast<int>(ceilf(ky - half_width_y));
    
    // Stoping point in the oversampled grid
    int x1 = static_cast<int>(floorf(kx + half_width_x));
    int y1 = static_cast<int>(floorf(ky + half_width_y));
   
    // Grid index of the first tap on each axis. Taps past the edge of the grid wrap around.
    const int ix0 = wrap_index(x0, Nx);
    const int iy0 = wrap_index(y0, Ny);

    // cache the kernel for x since it is reused across the y loop
    float cached_kernel_x[MAX_KERNEL_WIDTH+1];
    float cached_kernel_y[MAX_KERNEL_WIDTH+1];
    
    // Precompute kernel values for x dimension
    for( int x = x0, ix = ix0; x <= x1; ++x, ix = next_index(ix, Nx) ) {
        cached_kernel_x[x - x0] = kaiser_bessel_kernel_1d(((float)x - kx) / half_width_x, beta);
        if(chop) {
            cached_kernel_x[x - x0] *= get_chop_sign(ix); // Apply chop
        }
    }
    
    for( int y = y0, iy = iy0; y <= y1; ++y, iy = next_index(iy, Ny) ) {
        cached_kernel_y[y - y0] = kernel_norm * kaiser_bessel_kernel_1d(((float)y - ky) / half_width_y, beta);
        if(chop) {
            cached_kernel_y[y - y0] *= get_chop_sign(iy); // Apply chop
        }
    }
    

    c10::complex<float> accumulated_value(0.0f, 0.0f); // Initialize data value to zero
    //
    //  Gather data from the grid
    // 
    #pragma unroll
    for( int y = y0, iy = iy0; y <= y1; ++y, iy = next_index(iy, Ny) ) {
        float wy = cached_kernel_y[y - y0];

        for( int x = x0, ix = ix0; x <= x1; ++x, ix = next_index(ix, Nx) ) {
            float wx = wy * cached_kernel_x[x - x0]; // Reuse cached kernel value for x

                accumulated_value += grid[b][iy][ix] * wx;
            
        }
    }
    data[b][tid] = accumulated_value;
    
}


// Gridding Kernel: Spreads non-uniform data to a uniform oversampled grid
template<bool chop>
__global__ void interpolation_kernel_3d(
    const torch::PackedTensorAccessor32<float, 2, torch::RestrictPtrTraits> k_coords,
    torch::PackedTensorAccessor32<c10::complex<float>, 2, torch::RestrictPtrTraits> data,
    const torch::PackedTensorAccessor32<c10::complex<float>, 4, torch::RestrictPtrTraits> grid,
    const int N_b, const int N_k, const int Nx, const int Ny, const int Nz,
    const float half_width_x, const float half_width_y, const float half_width_z,
    const float beta, const float kernel_norm) {

    // Get the point and batch
    const int64_t global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_tid >= N_b * N_k) return;
    const int64_t b   = global_tid / N_k;
    const int64_t tid = global_tid % N_k;

    // K-space coordinates
    float kz = k_coords[tid][0];
    float ky = k_coords[tid][1];
    float kx = k_coords[tid][2];

    // A point with a non-finite coordinate has no place on the grid
    if( !isfinite(kx) || !isfinite(ky) || !isfinite(kz) ) {
        return;
    }
    kx = wrap_coordinate(kx, Nx);
    ky = wrap_coordinate(ky, Ny);
    kz = wrap_coordinate(kz, Nz);

    // Starting point in the oversampled grid
    int x0 = static_cast<int>(ceilf(kx - half_width_x));
    int y0 = static_cast<int>(ceilf(ky - half_width_y));
    int z0 = static_cast<int>(ceilf(kz - half_width_z));
    
    // Stoping point in the oversampled grid
    int x1 = static_cast<int>(floorf(kx + half_width_x));
    int y1 = static_cast<int>(floorf(ky + half_width_y));
    int z1 = static_cast<int>(floorf(kz + half_width_z));
    
    // Grid index of the first tap on each axis. Taps past the edge of the grid wrap around.
    const int ix0 = wrap_index(x0, Nx);
    const int iy0 = wrap_index(y0, Ny);
    const int iz0 = wrap_index(z0, Nz);

    //
    //  Gather data from the grid
    // 

    // Cache the kernel value for y and x since they are reused across the z loop
    float cached_kernel_x[MAX_KERNEL_WIDTH+1];
    float cached_kernel_y[MAX_KERNEL_WIDTH+1];
    float cached_kernel_z[MAX_KERNEL_WIDTH+1];

    // Precompute kernel values for x and y dimensions
    for( int y = y0, iy = iy0; y <= y1; ++y, iy = next_index(iy, Ny) ) {
        cached_kernel_y[y - y0] =  kaiser_bessel_kernel_1d(((float)y - ky) / half_width_y, beta);
        if(chop) {
            cached_kernel_y[y - y0] *= get_chop_sign(iy); // Apply chop
        }
    }

    for( int x = x0, ix = ix0; x <= x1; ++x, ix = next_index(ix, Nx) ) {
        cached_kernel_x[x - x0] = kaiser_bessel_kernel_1d(((float)x - kx) / half_width_x, beta);
        if(chop) {
            cached_kernel_x[x - x0] *= get_chop_sign(ix); // Apply chop
        }
    }

    for( int z = z0, iz = iz0; z <= z1; ++z, iz = next_index(iz, Nz) ) {
        cached_kernel_z[z - z0] = kernel_norm * kaiser_bessel_kernel_1d( ((float)z - kz) / half_width_z, beta);
        if(chop) {  
            cached_kernel_z[z - z0] *= get_chop_sign(iz); // Apply chop
        }
    }
    
    c10::complex<float>accumulated_value(0.0f, 0.0f); // Initialize data value to zero
    
    #pragma unroll
    for( int z = z0, iz = iz0; z <= z1; ++z, iz = next_index(iz, Nz) ) {
    
        float wz = cached_kernel_z[z - z0]; // Reuse cached kernel value for z
    
        for( int y = y0, iy = iy0; y <= y1; ++y, iy = next_index(iy, Ny) ) {

            float wy = wz * cached_kernel_y[y - y0]; // Reuse cached kernel value for y

            for( int x = x0, ix = ix0; x <= x1; ++x, ix = next_index(ix, Nx) ) {
            
                float wx = wy * cached_kernel_x[x - x0]; // Reuse cached kernel value for x
                accumulated_value += grid[b][iz][iy][ix] * wx;
            }
        }
    }
    data[b][tid] = accumulated_value;
    

}


at::Tensor nufft_gridding_cuda(
    at::Tensor kdata,
    at::Tensor coords,
    at::Tensor N,
    double width,
    double beta,
    bool chop) {
    
    // Check Kernel width
    TORCH_CHECK(width > 0 && width <= MAX_KERNEL_WIDTH, "Kernel width must be between 0 and " + std::to_string(MAX_KERNEL_WIDTH));

    // Check input
    TORCH_CHECK(kdata.device().is_cuda(), "NUFFT::Gridding Only GPU tensors supported - kdata is not on GPU");
    TORCH_CHECK(kdata.dtype() == torch::kComplexFloat, "NUFFT::Gridding Only complex float64 tensors supported kdata is not complex64");
    TORCH_CHECK(kdata.dim() == 2, "NUFFT::Gridding Expected 2D tensor for kdata (Nbatch, Npoints)");

    // Check coordinates
    TORCH_CHECK(coords.device().is_cuda(), "NUFFT::Gridding Only GPU tensors supported - coords is not on GPU");
    TORCH_CHECK(coords.dtype() == torch::kFloat, "NUFFT::Gridding Only float32 tensors supported");
    TORCH_CHECK(coords.dim() == 2, "NUFFT::Gridding Expected 2D tensor for coordinates");
    
    // Double check if this is 2D or 3D by looking at the second dimension of the coordinates
    const int N_dim = coords.size(1);
    TORCH_CHECK(coords.size(1) == 3 || coords.size(1) == 2, "NUFFT::Gridding Expected coordinate tensor of size (N, 3) or (N, 2)");

    // Check image size
    // TORCH_CHECK(N.device().is_cuda(), "NUFFT::Gridding Only GPU tensors supported - N is not on GPU");
    TORCH_CHECK(N.dim() == 1, "NUFFT::Gridding Expected 1D tensor for image size");
    TORCH_CHECK(N.size(0) == 3 || N.size(0) == 2, "NUFFT::Gridding Expected size to be 2D or 3D");

    // Multidevice guard to ensure that the correct device is used for the kernel launch
    const c10::cuda::OptionalCUDAGuard device_guard(kdata.device());
    auto stream = c10::cuda::getCurrentCUDAStream();

    // Number of points
    const int64_t N_b = kdata.size(0);
    const int64_t N_k = kdata.size(1);
    const int64_t N_total = N_b * N_k;
    const int64_t threads = 256;
    const int64_t blocks = (N_total + threads - 1) / threads;

    switch (N_dim) {

        case(2):{   
            // Allocate grid
            int64_t Ny = N[0].item<int64_t>();
            int64_t Nx = N[1].item<int64_t>();
            at::TensorOptions options = torch::TensorOptions().dtype(torch::kComplexFloat).device(torch::kCUDA);
            at::Tensor grid = torch::zeros( {N_b, Ny, Nx}, kdata.options());
            
            // Half width
            const float half_width_x = ((float)width) / 2.0;
            const float half_width_y = ((float)width) / 2.0;
            
            // Integrate the kernel to normalize it
            float kernel_norm = 1.0 / (4.0*half_width_x * half_width_y );

            // Launch the kernel    
            if( chop ){
                gridding_kernel_2d<true><<<blocks, threads, 0, stream>>>(
                    coords.packed_accessor32<float, 2, torch::RestrictPtrTraits>(),
                    kdata.packed_accessor32<c10::complex<float>, 2, torch::RestrictPtrTraits>(),
                    grid.packed_accessor32<c10::complex<float>, 3, torch::RestrictPtrTraits>(),
                    N_b, N_k,
                    Nx, Ny,
                    half_width_x, half_width_y,
                    beta, kernel_norm
                );    
            } else {
                gridding_kernel_2d<false><<<blocks, threads, 0, stream>>>(  
                    coords.packed_accessor32<float, 2, torch::RestrictPtrTraits>(),
                    kdata.packed_accessor32<c10::complex<float>, 2, torch::RestrictPtrTraits>(),
                    grid.packed_accessor32<c10::complex<float>, 3, torch::RestrictPtrTraits>(),
                    N_b, N_k, 
                    Nx, Ny,
                    half_width_x, half_width_y,
                    beta, kernel_norm
                );    
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            return grid;

        }break;

        case(3):{   
            // Allocate grid
            int64_t Nz = N[0].item<int64_t>();
            int64_t Ny = N[1].item<int64_t>();
            int64_t Nx = N[2].item<int64_t>();
            at::TensorOptions options = torch::TensorOptions().dtype(torch::kComplexFloat).device(torch::kCUDA);
            at::Tensor grid = torch::zeros( {N_b, Nz, Ny, Nx}, kdata.options());
            
            // Half width
            const float half_width_x = ((float)width) / 2.0;
            const float half_width_y = ((float)width) / 2.0;
            const float half_width_z = ((float)width) / 2.0;
            
            // Integrate the kernel to normalize it
            float kernel_norm = 1.0 / (8.0*half_width_x * half_width_y * half_width_z);

            // Launch the kernel
            if( chop ){
                gridding_kernel_3d<true><<<blocks, threads, 0, stream>>>(
                    coords.packed_accessor32<float, 2, torch::RestrictPtrTraits>(),
                    kdata.packed_accessor32<c10::complex<float>, 2, torch::RestrictPtrTraits>(),
                    grid.packed_accessor32<c10::complex<float>, 4, torch::RestrictPtrTraits>(),
                    N_b, N_k,
                    Nx, Ny, Nz,
                    half_width_x, half_width_y, half_width_z,
                    beta, kernel_norm
                );    
            }else{
                gridding_kernel_3d<false><<<blocks, threads, 0, stream>>>(
                    coords.packed_accessor32<float, 2, torch::RestrictPtrTraits>(),
                    kdata.packed_accessor32<c10::complex<float>, 2, torch::RestrictPtrTraits>(),
                    grid.packed_accessor32<c10::complex<float>, 4, torch::RestrictPtrTraits>(),
                    N_b, N_k,
                    Nx, Ny, Nz,
                    half_width_x, half_width_y, half_width_z,
                    beta, kernel_norm
                );    
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            return grid;

        }break;
    }

    // Should never reach here
    return at::Tensor();
}


// Size of the oversampled grid for an image axis of size n: ceil(oversamp * n), rounded up to
// an even size as in ops._oversamp_size. The chop only works on an even grid.
static inline int oversampled_size(int n, double oversamp) {
    int size = static_cast<int>(std::ceil(n * oversamp));
    return size + size % 2;
}

__host__ __device__ __forceinline__ float apodization_window(const int idx, const float width, const float beta, const int i, const int os_i, const bool chop) {
    // Calculate apodization of kaiser-bessel type, centered on pixel i / 2 like the DFT
    float x = (float)(idx - i / 2) / os_i;
    float apod = sqrtf(beta * beta - (M_PI * width * x) * (M_PI * width * x));
    apod /= sinhf(apod);

    // Chop in place of the fftshifts. On an even grid of size os_i, the centered DFT is
    // (-1)^c FFT((-1)^m x) (-1)^(os_i / 2), with m the index on the oversampled grid and c the
    // k-space index. Zero-padding puts pixel idx at m = idx + os_i / 2 - i / 2. The gridding and
    // interpolation kernels apply (-1)^c, and this applies (-1)^m (-1)^(os_i / 2).
    const int m = idx + os_i / 2 - i / 2;
    if (chop && (m + os_i / 2) % 2 == 1) {
        apod *= -1.0f; // Apply chop
    }

    return apod;
}

__global__ void apodization_kernel3(torch::PackedTensorAccessor32<c10::complex<float>, 4, torch::RestrictPtrTraits> output,
                                    const float width, 
                                    const float beta,
                                    const int nb, 
                                    const int nx, const int ny, const int nz,
                                    const int nx_os, const int ny_os, const int nz_os,
                                    const bool chop,
                                    const float scale) {                                

    // 1. Calculate global 3D coordinates
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    // 2. Boundary check
    if (x < nx && y < ny && z < nz) {
        // 3. Evaluate and multiply in-place
        float apod_z = apodization_window(z, width, beta, nz, nz_os, chop);
        apod_z *= apodization_window(y, width, beta, ny, ny_os, chop);
        apod_z *= apodization_window(x, width, beta, nx, nx_os, chop);
        apod_z *= scale; // Apply scaling factor

        for (int b = 0; b < nb; ++b) {
            output[b][z][y][x] *= apod_z;
        }
       
    }
}

__global__ void apodization_kernel2(torch::PackedTensorAccessor32<c10::complex<float>, 3, torch::RestrictPtrTraits> output,
                                    const float width, 
                                    const float beta,
                                    const int nb,
                                    const int nx, const int ny,
                                    const int nx_os, const int ny_os,
                                    const bool chop,
                                    const float scale) {                                

    // 1. Calculate global 2D coordinates
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // 2. Boundary check
    if (x < nx && y < ny) {
        // 3. Evaluate and multiply in-place
        float apod_x = apodization_window(x, width, beta, nx, nx_os, chop);
        float apod_y = apodization_window(y, width, beta, ny, ny_os, chop);

        for (int b = 0; b < nb; ++b) {
            output[b][y][x] *= apod_x * apod_y * scale;
        }
        
    }
}


void apodize_cuda(torch::Tensor output, double width, double beta, double oversamp, bool chop, double scale) {

    TORCH_CHECK(output.device().is_cuda(), "Only GPU tensors supported");
    TORCH_CHECK(output.dtype() == torch::kComplexFloat, "Only complex float32 tensors supported");
    TORCH_CHECK(output.dim() == 4 || output.dim() == 3, "Expected 2D or 3D tensor for apodization (Nbatchs, Nz, Ny, Nx) or (Nbatchs, Ny, Nx)");

    // Multidevice guard to ensure that the correct device is used for the kernel launch
    const c10::cuda::OptionalCUDAGuard device_guard(output.device());
    auto stream = c10::cuda::getCurrentCUDAStream();

    int N_dim = output.dim();

    switch(N_dim){

        case(3):{
            // Grab the size of the input tensor
            int nb = output.size(0); // Number of batches
            int ny = output.size(1);
            int nx = output.size(2);

            // Calculate oversampled dimensions
            int nx_os = oversampled_size(nx, oversamp);
            int ny_os = oversampled_size(ny, oversamp);
            
            // Define block and grid dimensions
            dim3 threadsPerBlock(16, 16); 
            dim3 numBlocks(
                (nx + threadsPerBlock.x - 1) / threadsPerBlock.x,
                (ny + threadsPerBlock.y - 1) / threadsPerBlock.y
            );

            apodization_kernel2<<<numBlocks, threadsPerBlock, 0, stream>>>(
                output.packed_accessor32<c10::complex<float>, 3, torch::RestrictPtrTraits>(),
                width, beta,
                nb, nx, ny,
                nx_os, ny_os,
                chop, scale
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }break;

        case(4):{
            // Grab the size of the input tensor
            int nb = output.size(0); // Number of batches
            int nz = output.size(1);
            int ny = output.size(2);
            int nx = output.size(3);
            
            // Calculate oversampled dimensions
            int nx_os = oversampled_size(nx, oversamp);
            int ny_os = oversampled_size(ny, oversamp);
            int nz_os = oversampled_size(nz, oversamp);
            
            // Define block and grid dimensions
            dim3 threadsPerBlock(8, 8, 8); 
            dim3 numBlocks(
                (nx + threadsPerBlock.x - 1) / threadsPerBlock.x,
                (ny + threadsPerBlock.y - 1) / threadsPerBlock.y,
                (nz + threadsPerBlock.z - 1) / threadsPerBlock.z
            );

            apodization_kernel3<<<numBlocks, threadsPerBlock, 0, stream>>>(
                output.packed_accessor32<c10::complex<float>, 4, torch::RestrictPtrTraits>(),
                width, beta,
                nb, nx, ny, nz,
                nx_os, ny_os, nz_os,
                chop, scale
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }break;

        default:{
            // Should never reach here due to the earlier check
            return;
        }break;
    }
}


at::Tensor nufft_interpolation_cuda(
    at::Tensor grid,
    at::Tensor coords,
    double width,
    double beta,
    bool chop) {
    
    // Check Kernel width
    TORCH_CHECK(width > 0 && width <= MAX_KERNEL_WIDTH, "Kernel width must be between 0 and " + std::to_string(MAX_KERNEL_WIDTH));
    
    // Check input
    TORCH_CHECK(grid.device().is_cuda(), "Only GPU tensors supported");
    TORCH_CHECK(grid.dtype() == torch::kComplexFloat, "Only complex float64 tensors supported");
    TORCH_CHECK(grid.dim() == 4 || grid.dim() == 3, "Expected 3D or 4D tensor (Nbatch, Nz, Ny, Nx) or (Nbatch, Ny, Nx)");

    // Check coordinates
    TORCH_CHECK(coords.device().is_cuda(), "NUFFT::Gridding Only GPU tensors supported");
    TORCH_CHECK(coords.dtype() == torch::kFloat, "NUFFT::Gridding Only float32 tensors supported");
    TORCH_CHECK(coords.dim() == 2, "NUFFT::Gridding Expected 2D tensor for coordinates");
    TORCH_CHECK(coords.size(1) == 3 || coords.size(1) == 2, "NUFFT::Gridding Expected coordinate tensor of size (N, 3) or (N, 2)");
    
    // Multidevice guard to ensure that the correct device is used for the kernel launch
    const c10::cuda::OptionalCUDAGuard device_guard(grid.device());
    auto stream = c10::cuda::getCurrentCUDAStream();

    // Get the number of dimensions to switch between 2D and 3D kernels
    const int N_dim = coords.size(1);
    
    // Allocate grid to contain the kspace data
    const int N_b = grid.size(0);
    const int N_k = coords.size(0);
    const int N_total = N_b * N_k;

    at::Tensor kdata = torch::zeros( {N_b, N_k}, grid.options());

    // Number of points
    const int threads = 256;
    const int blocks = (N_total + threads - 1) / threads;

    switch (N_dim) {

        case(2):{
            // Allocate grid
            const int64_t Ny = grid.size(1);
            const int64_t Nx = grid.size(2);
            
            // Half width
            const float half_width_x = ((float)width) / 2.0;
            const float half_width_y = ((float)width) / 2.0;

            // Integrate the kernel to normalize it
            float kernel_norm = 1.0 / (4.0*half_width_x * half_width_y);

            // Launch the kernel    
            if (chop){
                interpolation_kernel_2d<true><<<blocks, threads, 0, stream>>>(
                    coords.packed_accessor32<float, 2, torch::RestrictPtrTraits>(),
                    kdata.packed_accessor32<c10::complex<float>, 2, torch::RestrictPtrTraits>(),
                    grid.packed_accessor32<c10::complex<float>, 3, torch::RestrictPtrTraits>(),
                    N_b, N_k, 
                    Nx, Ny,
                    half_width_x, half_width_y,
                    beta, kernel_norm
                );  
            } else {
                interpolation_kernel_2d<false><<<blocks, threads, 0, stream>>>(
                    coords.packed_accessor32<float, 2, torch::RestrictPtrTraits>(),
                    kdata.packed_accessor32<c10::complex<float>, 2, torch::RestrictPtrTraits>(),
                    grid.packed_accessor32<c10::complex<float>, 3, torch::RestrictPtrTraits>(),
                    N_b, N_k, 
                    Nx, Ny,
                    half_width_x, half_width_y,
                    beta, kernel_norm
                );  
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            return kdata;

        }break;

        case(3):{
            // Allocate grid
            const int64_t Nz = grid.size(1);
            const int64_t Ny = grid.size(2);
            const int64_t Nx = grid.size(3);
            
            // Half width
            const float half_width_x = ((float)width) / 2.0;
            const float half_width_y = ((float)width) / 2.0;
            const float half_width_z = ((float)width) / 2.0;
            
            // Integrate the kernel to normalize it
            float kernel_norm = 1.0 / (8.0*half_width_x * half_width_y * half_width_z);

            // Launch the kernel
            if(chop){
                interpolation_kernel_3d<true><<<blocks, threads, 0, stream>>>(
                    coords.packed_accessor32<float, 2, torch::RestrictPtrTraits>(),
                    kdata.packed_accessor32<c10::complex<float>, 2, torch::RestrictPtrTraits>(),
                    grid.packed_accessor32<c10::complex<float>, 4, torch::RestrictPtrTraits>(),
                    N_b, N_k, 
                    Nx, Ny, Nz,
                    half_width_x, half_width_y, half_width_z,
                    beta, kernel_norm
                );  
            } else {
                interpolation_kernel_3d<false><<<blocks, threads, 0, stream>>>(
                    coords.packed_accessor32<float, 2, torch::RestrictPtrTraits>(),
                    kdata.packed_accessor32<c10::complex<float>, 2, torch::RestrictPtrTraits>(),
                    grid.packed_accessor32<c10::complex<float>, 4, torch::RestrictPtrTraits>(),
                    N_b, N_k, 
                    Nx, Ny, Nz,
                    half_width_x, half_width_y, half_width_z,
                    beta, kernel_norm
                );  
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            return kdata;

        }break;
    }

    // Should never reach here
    return at::Tensor();

}

TORCH_LIBRARY_IMPL(yanufft, CUDA, m) {
    m.impl("nufft_gridding", &nufft_gridding_cuda);
    m.impl("nufft_interpolation", &nufft_interpolation_cuda);
    m.impl("apodize", &apodize_cuda);
}

}