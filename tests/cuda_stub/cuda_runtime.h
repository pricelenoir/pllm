// A stub, not the CUDA SDK: just enough declarations for scripts/check_cuda.sh to type-check pllm's CUDA code
// with clang's CUDA front end on a machine without an NVIDIA toolkit (clang -x cuda -nocudainc).
// It says nothing about runtime behavior, which only nvcc and a run on a GPU can check.
#pragma once
#include <cmath>
#include <cstddef>

#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __forceinline__ __inline__ __attribute__((always_inline))
#include "__clang_cuda_builtin_vars.h"  // threadIdx, blockIdx, blockDim, gridDim (ships with clang)

struct dim3 {
  unsigned x, y, z;
  __host__ __device__ dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
struct uint2 { unsigned x, y; };
struct alignas(8) float2 { float x, y; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
struct alignas(16) float4 { float x, y, z, w; };
typedef struct CUstream_st* cudaStream_t;
enum cudaError_t { cudaSuccess = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };
struct cudaDeviceProp { char name[256]; int major, minor, multiProcessorCount; size_t totalGlobalMem; };

struct cudaFuncAttributes { int ptxVersion; };
template <class F> cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attributes, F* kernel);

cudaError_t cudaMalloc(void** p, size_t bytes);
cudaError_t cudaFree(void* p);
cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind);
cudaError_t cudaMemset(void* p, int value, size_t bytes);
cudaError_t cudaGetLastError();
const char* cudaGetErrorString(cudaError_t e);
cudaError_t cudaGetDeviceCount(int* n);
cudaError_t cudaSetDevice(int d);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int d);
cudaError_t cudaDeviceSynchronize();

// What clang lowers `kernel<<<grid, block, smem>>>(...)` to on the host side.
extern "C" __host__ __device__ int cudaConfigureCall(dim3 grid, dim3 block, size_t smem = 0, cudaStream_t s = nullptr);
extern "C" unsigned __cudaPushCallConfiguration(dim3 grid, dim3 block, size_t smem = 0, void* stream = nullptr);
extern "C" cudaError_t cudaLaunchKernel(const void* fn, dim3 grid, dim3 block, void** args, size_t smem, cudaStream_t s);

// Device-side intrinsics and math used by pllm.
__device__ unsigned __float_as_uint(float v);
__device__ float fminf(float a, float b);
__device__ float fabsf(float x);
__device__ float rintf(float x);
__device__ void __syncwarp();
__device__ float __int_as_float(int v);
__device__ float __uint_as_float(unsigned x);
__device__ float __shfl_xor_sync(unsigned mask, float v, int lane_mask, int width = 32);
__device__ int __shfl_xor_sync(unsigned mask, int v, int lane_mask, int width = 32);
__device__ unsigned __ballot_sync(unsigned mask, int predicate);
__device__ float __shfl_sync(unsigned mask, float v, int lane, int width = 32);
__device__ unsigned __shfl_sync(unsigned mask, unsigned v, int lane, int width = 32);
__device__ unsigned __byte_perm(unsigned x, unsigned y, unsigned selector);
__device__ int min(int a, int b);
__device__ void __syncthreads();
__device__ void sincosf(float x, float* s, float* c);
__device__ float expf(float x);
__device__ float sqrtf(float x);
__device__ float fmaxf(float a, float b);
__device__ float fmaf(float a, float b, float c);
