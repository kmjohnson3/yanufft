#include <ATen/Operators.h>
#include <ATen/ATen.h>
#include <torch/all.h>
#include <torch/library.h>
#include <omp.h>
#include <vector>

// Set a max width for cached kernels
#ifndef MAX_KERNEL_WIDTH
#define MAX_KERNEL_WIDTH 16
#endif 

namespace yanufft {


 float kaiser_bessel_kernel_1d(float x, float beta) {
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

// Grid index of tap idx on a grid of size n. The DFT is periodic, so taps past the edge
// of the oversampled grid wrap around to the other side.
static inline int wrap_index(int idx, int n) {
    int wrapped = idx % n;
    return wrapped < 0 ? wrapped + n : wrapped;
}

// The grid index after idx, wrapping around at the end of the grid
static inline int next_index(int idx, int n) {
    return idx + 1 == n ? 0 : idx + 1;
}

// Coordinate k moved into [0, n] by whole periods, so that the tap indices of any finite
// coordinate fit in an int. std::fmod is exact, so the kernel weights do not change.
static inline float wrap_coordinate(float k, int n) {
    float wrapped = std::fmod(k, (float)n);
    return wrapped < 0.0f ? wrapped + n : wrapped;
}

// Chop sign (-1)^idx of k-space grid index idx (see apodization_window_cpu)
static inline float get_chop_sign(int idx) {
    return (idx & 1) ? -1.0f : 1.0f;
}


/// Forward NUFFT with Image to K-space operator.
/// @param input  Image tensor, expected to be a 3D or 4D tensor of complex64 values of shape (Nbatch, Nz, Ny, Nx) or (Nbatch, Ny, Nx).
/// @param coord  Coordinate tensor, expected to be a 2D tensor of float32 values of size (N, 3) or (N, 2).
/// @param width  Width of the kernel in each dimension.
/// @param beta   Beta parameter for the kernel, used to control the shape of the kernel
/// @param chop   If true, the kernel is chopped to perform fft shift
///
/// @return kdata Tensor of size (Nbatch,N) and type complex64 
///
at::Tensor nufft_interpolation(at::Tensor input, at::Tensor coords, double width, double beta, bool chop) {
    
    // Check width
    TORCH_CHECK(width > 0 && width <= MAX_KERNEL_WIDTH, "Kernel width must be between 0 and " + std::to_string(MAX_KERNEL_WIDTH));

    // Check input
    TORCH_CHECK(input.device().is_cpu(), "Only CPU tensors supported");
    TORCH_CHECK(input.dtype() == torch::kComplexFloat, "Only complex float32 tensors supported");
    TORCH_CHECK(input.dim() == 4 || input.dim() == 3, "Expected 3D or 4D tensor");

    // Check coordinates
    TORCH_CHECK(coords.device().is_cpu(), "Only CPU tensors supported");
    TORCH_CHECK(coords.dtype() == torch::kFloat, "Only float32 tensors supported");
    TORCH_CHECK(coords.dim() == 2, "Expected 2D tensor for coordinates");
    TORCH_CHECK(coords.size(1) == 3 || coords.size(1) == 2, "Expected coordinate tensor of size (N, 3) or (N, 2)");

    // Grab access to the data for each tensor
    auto coordsA = coords.accessor<float, 2>();

    // Number of points and dimensions
    auto Npts = coords.size(0);
    auto Ndim = coords.size(1);
    auto Nbatch = input.size(0);

    // Allocate grid to contain the gridded data
    at::TensorOptions options = torch::TensorOptions().dtype(torch::kComplexFloat);
    at::Tensor kdata = torch::zeros( {input.size(0), Npts}, options);
    auto kdataA = kdata.accessor<c10::complex<float>, 2>();

    switch(Ndim){
        case(2):{
            // Grab access to the data for each tensor
            auto inputA = input.accessor<c10::complex<float>, 3>();

            // Set kernel parameters
            float half_width_x = width / 2.0;
            float half_width_y = width / 2.0;
            float param_x = beta;
            float param_y = beta;
            
            // Grab image size for bounds checking
            auto ny = input.size(1);
            auto nx = input.size(2);

            // Integrate the kernel to normalize it
            float kernel_norm = 1.0 / (4.0 * half_width_x * half_width_y );

            // Loop over all points
            #pragma omp parallel for
            for(auto idx=0; idx<Npts; ++idx){
                
                // Grab coordinate for that point
                auto ky = coordsA[idx][0];
                auto kx = coordsA[idx][1];

                // A point with a non-finite coordinate has no place on the grid
                if( !std::isfinite(kx) || !std::isfinite(ky) ){
                    continue;
                }
                kx = wrap_coordinate(kx, nx);
                ky = wrap_coordinate(ky, ny);
                
                // Start point
                auto x0 = static_cast<int>(std::ceil(kx - half_width_x));
                auto y0 = static_cast<int>(std::ceil(ky - half_width_y));

                // End point
                auto x1 = static_cast<int>(std::floor(kx + half_width_x));
                auto y1 = static_cast<int>(std::floor(ky + half_width_y));
                
                // Grid index of the first tap on each axis. Taps past the edge of the grid wrap around.
                const int ix0 = wrap_index(x0, nx);
                const int iy0 = wrap_index(y0, ny);

                // Cache the kernel for x since it is reused across the y loop
                float cached_kernel_x[MAX_KERNEL_WIDTH+1];
                for( int x = x0, ix = ix0; x <= x1; ++x, ix = next_index(ix, nx) ) {
                    cached_kernel_x[x - x0] = kaiser_bessel_kernel_1d(((float)x - kx) / half_width_x, param_x);
                    if(chop) {
                        cached_kernel_x[x - x0] *= get_chop_sign(ix); // Apply chop
                    }
                }

                // Cache the kernel for y since it is reused across the x loop
                float cached_kernel_y[MAX_KERNEL_WIDTH+1];
                for( int y = y0, iy = iy0; y <= y1; ++y, iy = next_index(iy, ny) ) {
                    cached_kernel_y[y - y0] = kernel_norm * kaiser_bessel_kernel_1d(((float)y - ky) / half_width_y, param_y);
                    if(chop) {
                        cached_kernel_y[y - y0] *= get_chop_sign(iy); // Apply chop
                    }
                }

                for(auto b = 0; b < Nbatch; ++b){
                    for(auto y = y0, iy = iy0; y<= y1; ++y, iy = next_index(iy, ny)){
                        float wy = cached_kernel_y[y - y0]; // Reuse cached kernel value for y

                        for(auto x = x0, ix = ix0; x<= x1; ++x, ix = next_index(ix, nx)){
                            float w = wy * cached_kernel_x[x - x0]; // Reuse cached kernel value for x
                           
                            kdataA[b][idx] += w * inputA[b][iy][ix];
                        }
                        
                    } // x-kernel
                } // y-kernel

            } // Points

            return kdata;
        }break;

        case(3):{
            // Grab access to the data for each tensor
            auto inputA = input.accessor<c10::complex<float>, 4>();

            // Set kernel parameters
            float half_width_x = width / 2.0;
            float half_width_y = width / 2.0;
            float half_width_z = width / 2.0;
            float param_x = beta;
            float param_y = beta;
            float param_z = beta;
            
            // Grab image size for bounds checking
            auto nz = input.size(1);
            auto ny = input.size(2);
            auto nx = input.size(3);

            // Integrate the kernel to normalize it
            float kernel_norm = 1.0 / (8.0 * half_width_x * half_width_y * half_width_z);

            // Loop over all points
            #pragma omp parallel for
            for(auto idx=0; idx<Npts; ++idx){
                
                // Grab coordinate for that point
                auto kz = coordsA[idx][0];
                auto ky = coordsA[idx][1];
                auto kx = coordsA[idx][2];

                // A point with a non-finite coordinate has no place on the grid
                if( !std::isfinite(kx) || !std::isfinite(ky) || !std::isfinite(kz) ){
                    continue;
                }
                kx = wrap_coordinate(kx, nx);
                ky = wrap_coordinate(ky, ny);
                kz = wrap_coordinate(kz, nz);
                
                // Start point
                auto x0 = static_cast<int>(std::ceil(kx - half_width_x));
                auto y0 = static_cast<int>(std::ceil(ky - half_width_y));
                auto z0 = static_cast<int>(std::ceil(kz - half_width_z));

                // End point
                auto x1 = static_cast<int>(std::floor(kx + half_width_x));
                auto y1 = static_cast<int>(std::floor(ky + half_width_y));
                auto z1 = static_cast<int>(std::floor(kz + half_width_z));
                
                // Grid index of the first tap on each axis. Taps past the edge of the grid wrap around.
                const int ix0 = wrap_index(x0, nx);
                const int iy0 = wrap_index(y0, ny);
                const int iz0 = wrap_index(z0, nz);

                // cache the kernels for x and y since they are reused across the z loop
                float cached_kernel_x[MAX_KERNEL_WIDTH+1];
                float cached_kernel_y[MAX_KERNEL_WIDTH+1];
                for( int y = y0, iy = iy0; y <= y1; ++y, iy = next_index(iy, ny) ) {
                    cached_kernel_y[y - y0] = kaiser_bessel_kernel_1d(((float)y - ky) / half_width_y, param_y);
                    if(chop) {
                        cached_kernel_y[y - y0] *= get_chop_sign(iy); // Apply chop
                    }
                }

                for( int x = x0, ix = ix0; x <= x1; ++x, ix = next_index(ix, nx) ) {
                    cached_kernel_x[x - x0] = kaiser_bessel_kernel_1d(((float)x - kx) / half_width_x, param_x);
                    if(chop) {
                        cached_kernel_x[x - x0] *= get_chop_sign(ix); // Apply chop
                    }
                }
                
                for(auto b = 0; b < Nbatch; ++b){
                    for(auto z = z0, iz = iz0; z <= z1; ++z, iz = next_index(iz, nz)){
                        float wz = kernel_norm * kaiser_bessel_kernel_1d(((float)z - kz) / half_width_z, param_z);
                        if( chop ){
                            wz *= get_chop_sign(iz);
                        }

                        for(auto y = y0, iy = iy0; y<= y1; ++y, iy = next_index(iy, ny)){
                            float wy = wz * cached_kernel_y[y - y0]; // Reuse cached kernel value for y

                            for(auto x = x0, ix = ix0; x<= x1; ++x, ix = next_index(ix, nx)){
                                float w = wy * cached_kernel_x[x - x0]; // Reuse cached kernel value for x
                                                                
                                kdataA[b][idx] += w * inputA[b][iz][iy][ix];
                            }
                            
                        } // x-kernel
                    } // y-kernel
                } // z-kernel

            } // Points

            return kdata;
        }break;
    }
    
    return kdata;
}


/// Adjoint NUFFT with K-space to image domain operator.
///
/// @param kdata  Tensor of size (Nbatch, N) and type complex64 
/// @param coord  Coordinate tensor, expected to be a 2D tensor of float32 values of size (N, 3).
/// @param N      Tensor of size (3,) and type int describing the size of the grid
/// @param width  Width of the kernel in each dimension.
/// @param beta   Beta parameter for the kernel, used to control the shape of the kernel
/// @param chop   If true, the kernel is chopped to perform fft shift
///
/// @return input  Image tensor, expected to be a 3D tensor of complex64 values.
///
at::Tensor nufft_gridding(at::Tensor kdata, at::Tensor coords, at::Tensor N, double width, double beta, bool chop) {
    
    // Check width 
    TORCH_CHECK(width > 0 && width <= MAX_KERNEL_WIDTH, "Kernel width must be between 0 and " + std::to_string(MAX_KERNEL_WIDTH));

    // Check input
    TORCH_CHECK(kdata.device().is_cpu(), "Only CPU tensors supported");
    TORCH_CHECK(kdata.dtype() == torch::kComplexFloat, "Only complex float64 tensors supported");
    TORCH_CHECK(kdata.dim() == 2, "Expected 2D tensor for kdata (Nbatch, N)");

    // Check coordinates
    TORCH_CHECK(coords.device().is_cpu(), "Only CPU tensors supported");
    TORCH_CHECK(coords.dtype() == torch::kFloat, "Only float32 tensors supported");
    TORCH_CHECK(coords.dim() == 2, "Expected 2D tensor for coordinates");
    TORCH_CHECK(coords.size(1) == 3 || coords.size(1) == 2, "Expected coordinate tensor of size (N, 3) or (N, 2)");

    // Check image size
    TORCH_CHECK(N.device().is_cpu(), "Only CPU tensors supported");
    TORCH_CHECK(N.dim() == 1, "Expected 1D tensor for image size");

    // Grab access to the data for each tensor
    auto kdataA = kdata.accessor<c10::complex<float>, 2>();
    auto coordsA = coords.accessor<float, 2>();

    // Number of points and dimensions
    auto Npts = coords.size(0);
    auto Ndim = coords.size(1);
    auto Nbatch = kdata.size(0);

    switch(Ndim){
        case(2):{

            // grab image size
            auto ny = N.accessor<long, 1>()[0];
            auto nx = N.accessor<long, 1>()[1];
            
            // Allocate grid to contain the gridded data
            at::TensorOptions options = torch::TensorOptions().dtype(torch::kComplexFloat);
            at::Tensor grid = torch::zeros( {Nbatch, ny, nx}, options);
            auto gridA = grid.accessor<c10::complex<float>, 3>();

            // Set kernel parameters
            float half_width_x = width / 2.0;
            float half_width_y = width / 2.0;
            float param_x = beta;
            float param_y = beta;
        
            // Integrate the kernel to normalize it
            float kernel_norm = 1.0 / ( 4.0 * half_width_x * half_width_y );

            #pragma omp parallel for
            for(auto idx=0; idx<Npts; ++idx){
                
                // Grab coordinate for that point
                auto ky = coordsA[idx][0];
                auto kx = coordsA[idx][1];

                // A point with a non-finite coordinate has no place on the grid
                if( !std::isfinite(kx) || !std::isfinite(ky) ){
                    continue;
                }
                kx = wrap_coordinate(kx, nx);
                ky = wrap_coordinate(ky, ny);
                
                // Start point
                auto x0 = static_cast<int>(std::ceil(kx - half_width_x));
                auto y0 = static_cast<int>(std::ceil(ky - half_width_y));

                // End point
                auto x1 = static_cast<int>(std::floor(kx + half_width_x));
                auto y1 = static_cast<int>(std::floor(ky + half_width_y));
                
                // Grid index of the first tap on each axis. Taps past the edge of the grid wrap around.
                const int ix0 = wrap_index(x0, nx);
                const int iy0 = wrap_index(y0, ny);

                // Cache the kernel for x since it is reused across the y loop
                float cached_kernel_x[MAX_KERNEL_WIDTH+1];
                float cached_kernel_y[MAX_KERNEL_WIDTH+1];

                for( int x = x0, ix = ix0; x <= x1; ++x, ix = next_index(ix, nx) ) {
                    cached_kernel_x[x - x0] = kaiser_bessel_kernel_1d(((float)x - kx) / half_width_x, param_x);
                    if(chop) {
                        cached_kernel_x[x - x0] *= get_chop_sign(ix); // Apply chop
                    }
                }

                for(auto y = y0, iy = iy0; y<= y1; ++y, iy = next_index(iy, ny)){
                    cached_kernel_y[y - y0] = kernel_norm * kaiser_bessel_kernel_1d(((float)y - ky) / (half_width_y), param_y);
                    if (chop){
                        cached_kernel_y[y - y0] *= get_chop_sign(iy);
                    }
                }

                for(auto b = 0; b < Nbatch; ++b){
                    for(auto y = y0, iy = iy0; y<= y1; ++y, iy = next_index(iy, ny)){
                        float wy = cached_kernel_y[y - y0];

                        for(auto x = x0, ix = ix0; x<= x1; ++x, ix = next_index(ix, nx)){
                            float w = wy * cached_kernel_x[x - x0]; // Reuse cached kernel value for x
                       
                            // Grab weighted data point
                            c10::complex<float> weighted_value = w * kdataA[b][idx];
                            float real_weighted_value = weighted_value.real();
                            float imag_weighted_value = weighted_value.imag();
                            
                            // Grab pointers to grid location
                            float *R = reinterpret_cast<float *>(&gridA[b][iy][ix].real_);
                            float *I = reinterpret_cast<float *>(&gridA[b][iy][ix].imag_);
                            
                            // Atomic adds to prevent race conditions
                            #pragma omp atomic
                            *R += real_weighted_value;
                            
                            #pragma omp atomic
                            *I += imag_weighted_value;
                        }

                    } // x-kernel
                } // y-kernel
            } // Points
            
            return grid;
        }break;

        case(3):{

            // grab image size
            auto nz = N.accessor<long, 1>()[0];
            auto ny = N.accessor<long, 1>()[1];
            auto nx = N.accessor<long, 1>()[2];
            
            // Allocate grid to contain the gridded data
            at::TensorOptions options = torch::TensorOptions().dtype(torch::kComplexFloat);
            at::Tensor grid = torch::zeros( {Nbatch, nz, ny, nx}, options);
            auto gridA = grid.accessor<c10::complex<float>, 4>();

            // Set kernel parameters
            float half_width_x = width / 2.0;
            float half_width_y = width / 2.0;
            float half_width_z = width / 2.0;
            float param_x = beta;
            float param_y = beta;
            float param_z = beta;
        
            // Integrate the kernel to normalize it
            float kernel_norm = 1.0 / ( 8.0 * half_width_x * half_width_y * half_width_z);

            #pragma omp parallel for
            for(auto idx=0; idx<Npts; ++idx){
                
                // Grab coordinate for that point
                auto kz = coordsA[idx][0];
                auto ky = coordsA[idx][1];
                auto kx = coordsA[idx][2];

                // A point with a non-finite coordinate has no place on the grid
                if( !std::isfinite(kx) || !std::isfinite(ky) || !std::isfinite(kz) ){
                    continue;
                }
                kx = wrap_coordinate(kx, nx);
                ky = wrap_coordinate(ky, ny);
                kz = wrap_coordinate(kz, nz);
                
                // Start point
                auto x0 = static_cast<int>(std::ceil(kx - half_width_x));
                auto y0 = static_cast<int>(std::ceil(ky - half_width_y));
                auto z0 = static_cast<int>(std::ceil(kz - half_width_z));

                // End point
                auto x1 = static_cast<int>(std::floor(kx + half_width_x));
                auto y1 = static_cast<int>(std::floor(ky + half_width_y));
                auto z1 = static_cast<int>(std::floor(kz + half_width_z));
                
                // Grid index of the first tap on each axis. Taps past the edge of the grid wrap around.
                const int ix0 = wrap_index(x0, nx);
                const int iy0 = wrap_index(y0, ny);
                const int iz0 = wrap_index(z0, nz);

                // cache the kernels for x and y since they are reused across the z loop
                float cached_kernel_x[MAX_KERNEL_WIDTH+1];
                float cached_kernel_y[MAX_KERNEL_WIDTH+1];
                float cached_kernel_z[MAX_KERNEL_WIDTH+1];  
                for( int y = y0, iy = iy0; y <= y1; ++y, iy = next_index(iy, ny) ) {
                    cached_kernel_y[y - y0] = kaiser_bessel_kernel_1d(((float)y - ky) / half_width_y, param_y);
                    if(chop) {
                        cached_kernel_y[y - y0] *= get_chop_sign(iy); // Apply chop
                    }
                }

                for( int x = x0, ix = ix0; x <= x1; ++x, ix = next_index(ix, nx) ) {
                    cached_kernel_x[x - x0] = kaiser_bessel_kernel_1d(((float)x - kx) / half_width_x, param_x);
                    if(chop) {
                        cached_kernel_x[x - x0] *= get_chop_sign(ix); // Apply chop
                    }
                }

                for( int z = z0, iz = iz0; z <= z1; ++z, iz = next_index(iz, nz) ) {
                    cached_kernel_z[z - z0] = kernel_norm*kaiser_bessel_kernel_1d(((float)z - kz) / half_width_z, param_z);
                    if(chop) {
                        cached_kernel_z[z - z0] *= get_chop_sign(iz); // Apply chop
                    }
                }

                for(auto b = 0; b < Nbatch; ++b){

                    for(auto z = z0, iz = iz0; z <= z1; ++z, iz = next_index(iz, nz)){
                        float wz = cached_kernel_z[z - z0]; // Reuse cached kernel value for z

                        for(auto y = y0, iy = iy0; y<= y1; ++y, iy = next_index(iy, ny)){
                            float wy = wz * cached_kernel_y[y - y0]; // Reuse cached kernel value for y 

                            for(auto x = x0, ix = ix0; x<= x1; ++x, ix = next_index(ix, nx)){
                                float w = wy * cached_kernel_x[x - x0]; // Reuse cached kernel value for x
                            
                                // Grab weighted data point
                                c10::complex<float> weighted_value = w * kdataA[b][idx];
                                float real_weighted_value = weighted_value.real();
                                float imag_weighted_value = weighted_value.imag();

                                // Grab pointers to grid location
                                float *R = reinterpret_cast<float *>(&gridA[b][iz][iy][ix].real_);
                                float *I = reinterpret_cast<float *>(&gridA[b][iz][iy][ix].imag_);
                                
                                // Atomic adds to prevent race conditions
                                #pragma omp atomic
                                *R += real_weighted_value;
                                
                                #pragma omp atomic
                                *I += imag_weighted_value;
                            }

                        } // x-kernel
                    } // y-kernel
                } // z-kernel

            } // Points
            return grid;

        }break;

    }

    // Should never get here but need to return something to compile
    at::TensorOptions options = torch::TensorOptions().dtype(torch::kComplexFloat);
    at::Tensor grid = torch::zeros( {1, 1, 1, 1}, options);
    return grid;
}

// Size of the oversampled grid for an image axis of size n: ceil(oversamp * n), rounded up to
// an even size as in ops._oversamp_size. The chop only works on an even grid.
static inline int oversampled_size(int n, double oversamp) {
    int size = static_cast<int>(std::ceil(n * oversamp));
    return size + size % 2;
}

float apodization_window_cpu(const int idx, const float width, const float beta, const int i, const int os_i, const bool chop) {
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

// Apodization kernel to correct for the roll-off of the interpolation kernel in the image domain
void apodize(torch::Tensor output, double width, double beta, double oversamp, bool chop, double scale) {
    
    // Check image size
    TORCH_CHECK(output.device().is_cpu(), "Only CPU tensors supported");
    TORCH_CHECK(output.dim() == 4 || output.dim() == 3, "Expected tensor of shape (Nbatch, Nz, Ny, Nx) or (Nbatch, Ny, Nx)");
    TORCH_CHECK(output.dtype() == torch::kComplexFloat, "Only complex float32 tensors supported");

    float scale_float = static_cast<float>(scale);
    int N_dim = output.dim();

    switch(N_dim){
        case(3):{
            // 2D Image Case
            auto gridA = output.accessor<c10::complex<float>, 3>();

            int nbatch = output.size(0);
            int ny = output.size(1);
            int nx = output.size(2);

            int nx_os = oversampled_size(nx, oversamp);
            int ny_os = oversampled_size(ny, oversamp);

            // Precompute the apodization factors for each dimension and apply them to the grid
            at::TensorOptions options = torch::TensorOptions().dtype(torch::kFloat32);
            at::Tensor apod_tensor_x = torch::empty( {nx}, options);
            at::Tensor apod_tensor_y = torch::empty( {ny}, options);
            
            auto winx = apod_tensor_x.accessor<float, 1>();
            auto winy = apod_tensor_y.accessor<float, 1>();

            for(int x = 0; x < nx; ++x) {
                winx[x] = apodization_window_cpu(x, width, beta, nx, nx_os, chop);
            }
            for(int y = 0; y < ny; ++y) {
                winy[y] = scale_float * apodization_window_cpu(y, width, beta, ny, ny_os, chop);
            }

            #pragma omp parallel for
            for(int y = 0; y < ny; ++y) {
                for(int x = 0; x < nx; ++x) {
                    c10::complex<float>apod_total(winx[x] * winy[y], 0.0f);
                    for (int b = 0; b < nbatch; ++b) {
                        gridA[b][y][x] *= apod_total;
                    }
                }
            }
        }break;

        case(4):{
            // 3D Image Case
            auto gridA = output.accessor<c10::complex<float>, 4>();

            int nbatch = output.size(0);
            int nz = output.size(1);
            int ny = output.size(2);
            int nx = output.size(3);

            int nx_os = oversampled_size(nx, oversamp);
            int ny_os = oversampled_size(ny, oversamp);
            int nz_os = oversampled_size(nz, oversamp);
            
            auto options = torch::TensorOptions().dtype(torch::kFloat32);
            
            // Precompute the apodization factors for each dimension and apply them to the grid
            at::Tensor apod_tensor_z = torch::empty( {nz}, options);
            auto winz = apod_tensor_z.accessor<float, 1>();
            for(int z = 0; z < nz; ++z) {
                winz[z] = scale_float * apodization_window_cpu(z, width, beta, nz, nz_os, chop);
            }

            at::Tensor apod_tensor_y = torch::empty( {ny}, options);
            auto winy = apod_tensor_y.accessor<float, 1>();
            for(int y = 0; y < ny; ++y) {
                winy[y] = apodization_window_cpu(y, width, beta, ny, ny_os, chop);
            }

            at::Tensor apod_tensor_x = torch::empty( {nx}, options);
            auto winx = apod_tensor_x.accessor<float, 1>();
            for(int x = 0; x < nx; ++x) {   
                winx[x] = apodization_window_cpu(x, width, beta, nx, nx_os, chop);
            }


            #pragma omp parallel for
            for(int z = 0; z < nz; ++z) {
                for(int y = 0; y < ny; ++y) {
                    for(int x = 0; x < nx; ++x) {
                        c10::complex<float>apod_total(winx[x] * winy[y] * winz[z], 0.0f);
                        for (int b = 0; b < nbatch; ++b) {
                            gridA[b][z][y][x] *= apod_total;
                        }
                    }
                }
            }
        }break;
    }
    
}



TORCH_LIBRARY(yanufft, m) {
   m.def("nufft_interpolation(Tensor input, Tensor coords, float width, float beta, bool chop) -> Tensor");
   m.def("nufft_gridding(Tensor input, Tensor coords, Tensor N, float width, float beta, bool chop) -> Tensor");
   m.def("apodize(Tensor output, float width, float beta, float oversamp, bool chop, float scale) -> ()");
}

TORCH_LIBRARY_IMPL(yanufft, CPU, m) {
  m.impl("nufft_interpolation", &nufft_interpolation);
  m.impl("nufft_gridding", &nufft_gridding);
  m.impl("apodize", &apodize);
}

}