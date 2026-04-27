#include "cuda_backend.h"

#include <math.h>
#include <cufft.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

/*
--------------------------------------------------------------------------------------------------------------------------
 CUDA Macros
--------------------------------------------------------------------------------------------------------------------------
*/

// Macro for intellisense not to bother me with launch calls.
#ifdef __INTELLISENSE__
#define CUDA_LAUNCH(kernel, grid, block, ...) kernel(__VA_ARGS__)
#else
#define CUDA_LAUNCH(kernel, grid, block, ...) kernel<<<(grid), (block), 0, stream::get()>>>(__VA_ARGS__);
#endif

// Checks CUDA methods for errors.
#ifndef NDEBUG
#define CUFFT_CHECK(x)      do { cufftResult _s = (x); if (_s != CUFFT_SUCCESS) CUDA_ERROR("CUFFT ERROR"); } while(0)
#define CUDA_CHECK(x)       do { cudaError_t err = (x); if(err != cudaSuccess) CUDA_ERROR("CUDA ERROR"); } while(0)
#else
#define CUFFT_CHECK(x)      (x)
#define CUDA_CHECK(x)       (x)
#endif
/*
--------------------------------------------------------------------------------------------------------------------------
 Global Stream Class
--------------------------------------------------------------------------------------------------------------------------
*/

// Global Stream class.
class stream
{
public:
    // Global device stream used by all ops.
    static inline cudaStream_t get()
    {
        static cudaStream_t device_stream = nullptr;

        if (!device_stream)
            CUDA_CHECK(cudaStreamCreateWithFlags(&device_stream, cudaStreamNonBlocking));

        return device_stream;
    }
};

/*
--------------------------------------------------------------------------------------------------------------------------
 Memory Pool functions
--------------------------------------------------------------------------------------------------------------------------
*/

// Get your free GPU memory here! Freshly zeroed!

void* MemPool::allocate(size_t byte_size)
{
    if (!byte_size) return nullptr;
    void* data_ptr = nullptr;
    CUDA_CHECK(cudaMallocAsync(&data_ptr, byte_size, stream::get()));
    CUDA_CHECK(cudaMemsetAsync(data_ptr, 0, byte_size, stream::get()));
    return data_ptr;
}

// Recicle your GPU memory here!

void MemPool::free(void* data_ptr)
{
    if (!data_ptr) return;
    CUDA_CHECK(cudaFreeAsync(data_ptr, stream::get()));
}

/*
--------------------------------------------------------------------------------------------------------------------------
 Internal Cuda Methods Namespace
--------------------------------------------------------------------------------------------------------------------------
*/

// Sets the data to zero for the specified byte size.

void cuda_methods::zero_data(void* data_ptr, size_t byte_size)
{
    CUDA_CHECK(cudaMemsetAsync(data_ptr, 0, byte_size, stream::get()));
}

// Copies the data from the CPU pointer to the GPU pointer.

void cuda_methods::copy_cpu_to_gpu(void* gpu_data_ptr, const void* cpu_data_ptr, size_t byte_size)
{
    CUDA_CHECK(cudaMemcpyAsync(gpu_data_ptr, cpu_data_ptr, byte_size, cudaMemcpyHostToDevice, stream::get()));
    CUDA_CHECK(cudaStreamSynchronize(stream::get()));
}

// Copies the data from the GPU pointer to the CPU pointer.

void cuda_methods::copy_gpu_to_cpu(void* cpu_data_ptr, const void* gpu_data_ptr, size_t byte_size)
{
    CUDA_CHECK(cudaMemcpyAsync(cpu_data_ptr, gpu_data_ptr, byte_size, cudaMemcpyDeviceToHost, stream::get()));
    CUDA_CHECK(cudaStreamSynchronize(stream::get()));
}

// Copies data from one GPU poiner to another GPU pointer.

void cuda_methods::copy_gpu_to_gpu(void* dst_ptr, const void* src_ptr, size_t byte_size)
{
    CUDA_CHECK(cudaMemcpyAsync(dst_ptr, src_ptr, byte_size, cudaMemcpyDeviceToDevice, stream::get()));
}

// Waits until global stream is done.

void cuda_methods::synchronize()
{
    CUDA_CHECK(cudaStreamSynchronize(stream::get()));
}

// Set gradient element value to one for backprop.

void cuda_methods::set_to_one(void* data_ptr)
{
    static float one = 1.f;
    CUDA_CHECK(cudaMemcpyAsync(data_ptr, &one, sizeof(float), cudaMemcpyHostToDevice, stream::get()));
}

/*
--------------------------------------------------------------------------------------------------------------------------
 cuFFT Accelerated Fourier Methods - Pruned Separable Version
--------------------------------------------------------------------------------------------------------------------------
*/

class cufft_plan_cache
{
private:
    int cached_N = 0;
    int cached_mx = -1;

    int pitch = 0;       // N / 2 + 1
    int spec_count = 0;  // N * pitch
    int grid_count = 0;  // N * N

    cufftHandle y_c2c = 0;          // length-N C2C, batched over j = 0..mx, strided by pitch
    cufftHandle x_z2d_single = 0;   // N batched length-N Z2D
    cufftHandle x_z2d_double = 0;   // 2*N batched length-N Z2D
    cufftHandle x_d2z = 0;          // N batched length-N D2Z

    cufftDoubleComplex* spectral_work = nullptr; // 2 * spec_count
    double* real_work = nullptr;                 // 2 * grid_count

    void destroy()
    {
        if (cached_N)
        {
            MemPool::free(spectral_work);
            MemPool::free(real_work);

            cufftDestroy(y_c2c);
            cufftDestroy(x_z2d_single);
            cufftDestroy(x_z2d_double);
            cufftDestroy(x_d2z);

            spectral_work = nullptr;
            real_work = nullptr;

            y_c2c = 0;
            x_z2d_single = 0;
            x_z2d_double = 0;
            x_d2z = 0;
        }

        cached_N = 0;
        cached_mx = -1;
        pitch = 0;
        spec_count = 0;
        grid_count = 0;
    }

public:
    ~cufft_plan_cache()
    {
        destroy();
    }

    void ensure(int N, int mx)
    {
        if (N == cached_N && mx == cached_mx)
        {
            cudaStream_t s = stream::get();

            CUFFT_CHECK(cufftSetStream(y_c2c, s));
            CUFFT_CHECK(cufftSetStream(x_z2d_single, s));
            CUFFT_CHECK(cufftSetStream(x_z2d_double, s));
            CUFFT_CHECK(cufftSetStream(x_d2z, s));
            return;
        }

        destroy();

        cached_N = N;
        cached_mx = mx;

        pitch = N / 2 + 1;
        spec_count = N * pitch;
        grid_count = N * N;

        int n1[1] = { N };

        /*
            y_c2c layout:

                spectral[y * pitch + j]

            For a fixed j, the y column is strided by pitch.
            We batch over j = 0..mx only.
        */

        int y_embed[1] = { N };

        CUFFT_CHECK(cufftPlanMany(
            &y_c2c,
            1,
            n1,
            y_embed,
            pitch,
            1,
            y_embed,
            pitch,
            1,
            CUFFT_Z2Z,
            mx + 1
        ));

        /*
            x_z2d layouts:

                input:  spectral[y * pitch + j]
                output: real[y * N + x]

            Batched over y rows.
        */

        int z_embed[1] = { pitch };
        int r_embed[1] = { N };

        CUFFT_CHECK(cufftPlanMany(
            &x_z2d_single,
            1,
            n1,
            z_embed,
            1,
            pitch,
            r_embed,
            1,
            N,
            CUFFT_Z2D,
            N
        ));

        CUFFT_CHECK(cufftPlanMany(
            &x_z2d_double,
            1,
            n1,
            z_embed,
            1,
            pitch,
            r_embed,
            1,
            N,
            CUFFT_Z2D,
            2 * N
        ));

        CUFFT_CHECK(cufftPlanMany(
            &x_d2z,
            1,
            n1,
            r_embed,
            1,
            N,
            z_embed,
            1,
            pitch,
            CUFFT_D2Z,
            N
        ));

        cudaStream_t s = stream::get();

        CUFFT_CHECK(cufftSetStream(y_c2c, s));
        CUFFT_CHECK(cufftSetStream(x_z2d_single, s));
        CUFFT_CHECK(cufftSetStream(x_z2d_double, s));
        CUFFT_CHECK(cufftSetStream(x_d2z, s));

        spectral_work = (cufftDoubleComplex*)MemPool::allocate(2 * spec_count * sizeof(cufftDoubleComplex));
        real_work = (double*)MemPool::allocate(2 * grid_count * sizeof(double));
    }

    cufftHandle y_plan() const { return y_c2c; }
    cufftHandle x_z2d_1_plan() const { return x_z2d_single; }
    cufftHandle x_z2d_2_plan() const { return x_z2d_double; }
    cufftHandle x_d2z_plan() const { return x_d2z; }

    cufftDoubleComplex* spec() const { return spectral_work; }
    double* real() const { return real_work; }

    int get_pitch() const { return pitch; }
    int get_spec_count() const { return spec_count; }
    int get_grid_count() const { return grid_count; }

    static cufft_plan_cache& get(int N, int mx)
    {
        static cufft_plan_cache cache;
        cache.ensure(N, mx);
        return cache;
    }
};

__global__ void Kernel_pack_values_pruned(cufftDoubleComplex* __restrict__ spectrum, const complex* __restrict__ values, int mx, int N, int pitch, int spec_count)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= spec_count) return;

    int j = idx % pitch;
    int row = idx / pitch;

    
    int k = (row <= N / 2) ? row : row - N;

    cufftDoubleComplex out;
    out.x = 0.0;
    out.y = 0.0;

    if (j <= mx && k >= -mx && k <= mx)
    {
        int mode = j + (k + mx) * (mx + 1);

        complex c = values[mode];

        double ph = ((j + abs(k)) & 1) ? -1.0 : 1.0;

        out.x = ph * c.a;
        out.y = ph * c.b;
    }

    spectrum[idx] = out;
}

__global__ void Kernel_pack_KS_derivatives_pruned(cufftDoubleComplex* __restrict__ spectra, const complex* __restrict__ values, double inv_Lx, double inv_Ly, int mx, int N, int pitch, int spec_count)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= spec_count) return;

    int j = idx % pitch;
    int row = idx / pitch;
    int k = (row <= N / 2) ? row : row - N;

    cufftDoubleComplex dx;
    cufftDoubleComplex dy;

    dx.x = 0.0;
    dx.y = 0.0;
    dy.x = 0.0;
    dy.y = 0.0;

    if (j <= mx && k >= -mx && k <= mx)
    {
        int mode = j + (k + mx) * (mx + 1);

        complex c = values[mode];

        double ph = ((j + abs(k)) & 1) ? -1.0 : 1.0;

        double kx = double(j) * inv_Lx;
        double ky = double(k) * inv_Ly;

        // u_x_hat = i * (j/Lx) * u_hat
        dx.x = ph * (-c.b * kx);
        dx.y = ph * (c.a * kx);

        // u_y_hat = i * (k/Ly) * u_hat
        dy.x = ph * (-c.b * ky);
        dy.y = ph * (c.a * ky);
    }

    spectra[idx] = dx;
    spectra[spec_count + idx] = dy;
}

__global__ void Kernel_square_gradients_contiguous(double* __restrict__ fields, int grid_count)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;

    if (p >= grid_count) return;

    double dx = fields[p];
    double dy = fields[grid_count + p];

    fields[p] = dx * dx + dy * dy;
}

__global__ void Kernel_extract_pruned_spectrum_to_values(complex* __restrict__ values, const cufftDoubleComplex* __restrict__ spectrum, double norm, int mx, int N, int pitch)
{
    int mode = blockIdx.x * blockDim.x + threadIdx.x;

    int width = mx + 1;
    int mode_count = width * (2 * mx + 1);

    if (mode >= mode_count) return;

    int j = mode % width;
    int k = mode / width - mx;

    int row = (k >= 0) ? k : N + k;

    cufftDoubleComplex z = spectrum[row * pitch + j];

    double ph = ((j + abs(k)) & 1) ? -norm : norm;

    values[mode].a = ph * z.x;
    values[mode].b = ph * z.y;
}

__global__ void Kernel_project_x_half_spectrum_for_z2d(cufftDoubleComplex* __restrict__ spectra, int N, int pitch, int spec_count, int field_count)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;

    int total = field_count * N;
    if (p >= total) return;

    int field = p / N;
    int y = p - field * N;

    cufftDoubleComplex* row = spectra + field * spec_count + y * pitch;

    row[0].y = 0.0;

    if ((N & 1) == 0)
    {
        row[N / 2].x = 0.0;
        row[N / 2].y = 0.0;
    }
}

__global__ void Kernel_KS_update_from_pruned_spectrum(complex* __restrict__ values, const cufftDoubleComplex* __restrict__ spectrum, double dt, double inv_Lx, double inv_Ly, double norm, int mx, int N, int pitch)
{
    int mode = blockIdx.x * blockDim.x + threadIdx.x;

    int width = mx + 1;
    int mode_count = width * (2 * mx + 1);

    if (mode >= mode_count) return;

    int j = mode % width;
    int k = mode / width - mx;

    if (j == 0 && k == 0)
    {
        values[mode].a = 0.0;
        values[mode].b = 0.0;
        return;
    }

    int row = (k >= 0) ? k : N + k;

    cufftDoubleComplex z = spectrum[row * pitch + j];

    double ph = ((j + abs(k)) & 1) ? -norm : norm;

    double nonl_a = ph * z.x;
    double nonl_b = ph * z.y;

    double kx = double(j) * inv_Lx;
    double ky = double(k) * inv_Ly;

    double q2 = kx * kx + ky * ky;
    double linear = q2 - q2 * q2;
    double denom = 1.0 - dt * linear;

    values[mode].a = (values[mode].a - 0.5 * dt * nonl_a) / denom;
    values[mode].b = (values[mode].b - 0.5 * dt * nonl_b) / denom;
}

__global__ void Kernel_enforce_j0_hermitian(complex* __restrict__ values, int mx)
{
    int k_abs = blockIdx.x * blockDim.x + threadIdx.x;

    int width = mx + 1;

    if (k_abs == 0)
    {
        int zero = 0 + mx * width;
        values[zero].b = 0.0;
        return;
    }

    if (k_abs > mx) return;

    int pos = 0 + (mx + k_abs) * width;
    int neg = 0 + (mx - k_abs) * width;

    complex vp = values[pos];
    complex vn = values[neg];

    double re = 0.5 * (vp.a + vn.a);
    double im = 0.5 * (vp.b - vn.b);

    values[pos].a = re;
    values[pos].b = im;

    values[neg].a = re;
    values[neg].b = -im;
}

void fourier_methods::dump_grid(double* grid, const complex* values, int mx, int N)
{
    cufft_plan_cache& plans = cufft_plan_cache::get(N, mx);

    constexpr int block = 256;

    cufftDoubleComplex* spec = plans.spec();

    CUDA_LAUNCH(
        Kernel_pack_values_pruned,
        (plans.get_spec_count() + block - 1) / block,
        block,
        spec,
        values,
        mx,
        N,
        plans.get_pitch(),
        plans.get_spec_count()
    );
    CUDA_CHECK(cudaGetLastError());

    CUFFT_CHECK(cufftExecZ2Z(
        plans.y_plan(),
        spec,
        spec,
        CUFFT_INVERSE
    ));

    CUDA_LAUNCH(
        Kernel_project_x_half_spectrum_for_z2d,
        (N + block - 1) / block,
        block,
        spec,
        N,
        plans.get_pitch(),
        plans.get_spec_count(),
        1
    );
    CUDA_CHECK(cudaGetLastError());

    CUFFT_CHECK(cufftExecZ2D(
        plans.x_z2d_1_plan(),
        spec,
        grid
    ));
}

void fourier_methods::fft(const double* grid, complex* values, int mx, int N)
{
    cufft_plan_cache& plans = cufft_plan_cache::get(N, mx);

    constexpr int block = 256;

    cufftDoubleComplex* spec = plans.spec();

    CUFFT_CHECK(cufftExecD2Z(
        plans.x_d2z_plan(),
        const_cast<double*>(grid),
        spec
    ));

    CUFFT_CHECK(cufftExecZ2Z(
        plans.y_plan(),
        spec,
        spec,
        CUFFT_FORWARD
    ));

    double norm = 1.0 / double(N * N);

    int mode_count = (mx + 1) * (2 * mx + 1);

    CUDA_LAUNCH(
        Kernel_extract_pruned_spectrum_to_values,
        (mode_count + block - 1) / block,
        block,
        values,
        spec,
        norm,
        mx,
        N,
        plans.get_pitch()
    );
    CUDA_CHECK(cudaGetLastError());
}

void fourier_methods::step_KS(double dt, complex* values, double Lx, double Ly, int mx, int N)
{
    cufft_plan_cache& plans = cufft_plan_cache::get(N, mx);

    constexpr int block = 256;

    int spec_count = plans.get_spec_count();
    int grid_count = plans.get_grid_count();

    double inv_Lx = 1.0 / Lx;
    double inv_Ly = 1.0 / Ly;
    double norm = 1.0 / double(N * N);

    cufftDoubleComplex* spec = plans.spec();
    double* fields = plans.real();

    /*
        Pack two derivative spectra:

            spec[0 : spec_count]                  = u_x spectrum
            spec[spec_count : 2 * spec_count]     = u_y spectrum

        This also explicitly zeros inactive j/k modes, so no cudaMemset is needed.
    */

    CUDA_LAUNCH(
        Kernel_pack_KS_derivatives_pruned,
        (spec_count + block - 1) / block,
        block,
        spec,
        values,
        inv_Lx,
        inv_Ly,
        mx,
        N,
        plans.get_pitch(),
        spec_count
    );
    CUDA_CHECK(cudaGetLastError());

    /*
        Pruned y inverse:

            only j = 0..mx columns are transformed.

        Do it once for u_x and once for u_y.
    */

    CUFFT_CHECK(cufftExecZ2Z(
        plans.y_plan(),
        spec,
        spec,
        CUFFT_INVERSE
    ));

    CUFFT_CHECK(cufftExecZ2Z(
        plans.y_plan(),
        spec + spec_count,
        spec + spec_count,
        CUFFT_INVERSE
    ));

    CUDA_LAUNCH(
        Kernel_project_x_half_spectrum_for_z2d,
        (2 * N + block - 1) / block,
        block,
        spec,
        N,
        plans.get_pitch(),
        spec_count,
        2
    );
    CUDA_CHECK(cudaGetLastError());

    /*
        x inverse:

            batched over 2*N real rows.

        Output layout:

            fields[0 : grid_count]                  = u_x(x,y)
            fields[grid_count : 2 * grid_count]     = u_y(x,y)
    */

    CUFFT_CHECK(cufftExecZ2D(
        plans.x_z2d_2_plan(),
        spec,
        fields
    ));

    /*
        Overwrite u_x field with:

            u_x^2 + u_y^2

        This becomes the nonlinear physical grid.
    */

    CUDA_LAUNCH(
        Kernel_square_gradients_contiguous,
        (grid_count + block - 1) / block,
        block,
        fields,
        grid_count
    );
    CUDA_CHECK(cudaGetLastError());

    /*
        Forward nonlinear grid:

            x direction first, for every y row.
    */

    CUFFT_CHECK(cufftExecD2Z(
        plans.x_d2z_plan(),
        fields,
        spec
    ));

    /*
        Pruned y forward:

            only j = 0..mx columns are needed for the retained modes.
    */

    CUFFT_CHECK(cufftExecZ2Z(
        plans.y_plan(),
        spec,
        spec,
        CUFFT_FORWARD
    ));

    /*
        Update retained Fourier coefficients.
    */

    int mode_count = (mx + 1) * (2 * mx + 1);

    CUDA_LAUNCH(
        Kernel_KS_update_from_pruned_spectrum,
        (mode_count + block - 1) / block,
        block,
        values,
        spec,
        dt,
        inv_Lx,
        inv_Ly,
        norm,
        mx,
        N,
        plans.get_pitch()
    );
    CUDA_CHECK(cudaGetLastError());

    CUDA_LAUNCH(
        Kernel_enforce_j0_hermitian,
        (mx + 1 + block - 1) / block,
        block,
        values,
        mx
    );
    CUDA_CHECK(cudaGetLastError());
}
