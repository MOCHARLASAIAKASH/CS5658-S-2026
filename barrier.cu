
#include <stdio.h>
#include <cuda_runtime.h>

__device__ int barrier_count = 0;

__device__ void custom_barrier(int total_threads)
{
    
    atomicAdd(&barrier_count, 1);

    __threadfence();
    
    while (atomicAdd(&barrier_count, 0) < total_threads)
    {
    }
    __syncthreads();

    
    if (threadIdx.x == 0)
    {
        atomicExch(&barrier_count, 0);
    }
    __syncthreads();
}

__global__ void barrier_kernel()
{
    int tid = threadIdx.x;
    int total_threads = blockDim.x;

    printf("Thread %d: Before barrier\n", tid);
    custom_barrier(total_threads);

    printf("Thread %d: After barrier\n", tid);
}

int main()
{
    int threads = 8;

    printf("Launching %d threads...\n\n", threads);

    barrier_kernel<<<1, threads>>>();

    cudaDeviceSynchronize();

    cudaError_t error = cudaGetLastError();

    if (error != cudaSuccess)
    {
        printf("CUDA Error: %s\n", cudaGetErrorString(error));
        return 1;
    }

    printf("\nBarrier completed successfully.\n");

    return 0;
}
