#pragma once
#include "complex.h"

// Include stddef.h for size_t.
#include <stddef.h>

// Cuda error function and macro to be defined with chaotic error pipeline.
extern void cuda_error(const char* msg, int line, const char* file);
#define CUDA_ERROR(msg)	cuda_error(msg, __LINE__, __FILE__)

// MemPool class. Controls all CUDA allocations done by this library.
// Currently uses the default cudaMallocAsync/cudaFreeAsync.
class MemPool
{
	MemPool() = delete;

public:
	// Get your free GPU memory here! Freshly zeroed!
	static void* allocate(size_t byte_size);

	// Recicle your GPU memory here!
	static void free(void* data_ptr);
};

// cuda namespace: Contains basic CUDA utilities used by the library, such 
// as device transfers, memory zeroing, and stream synchronization.
namespace cuda_methods
{
	// Sets the data to zero for the specified byte size.
	void zero_data(void* data_ptr, size_t byte_size);

	// Copies the data from the CPU pointer to the GPU pointer.
	void copy_cpu_to_gpu(void* gpu_data_ptr, const void* cpu_data_ptr, size_t byte_size);

	// Copies the data from the GPU pointer to the CPU pointer.
	void copy_gpu_to_cpu(void* cpu_data_ptr, const void* gpu_data_ptr, size_t byte_size);

	// Copies data from one GPU poiner to another GPU pointer.
	void copy_gpu_to_gpu(void* dst_ptr, const void* src_ptr, size_t byte_size);

	// Waits until global stream is done.
	void synchronize();

	// Set gradient element value to one for backprop.
	void set_to_one(void* data_ptr);
}

// Fourier Functions namespace.
namespace fourier_methods
{
	void dump_grid(double* grid, const complex* values, int mx, int N);

	void fft(const double* grid, complex* values, int mx, int N);

	void step_KS(double dt, complex* values, double Lx, double Ly, int mx, int N);
}