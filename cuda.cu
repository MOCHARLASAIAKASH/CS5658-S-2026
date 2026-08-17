
#include <stdio.h>
#include <cuda_runtime.h>

int main() {
    int deviceCount;

    cudaGetDeviceCount(&deviceCount);
 
    printf("Number of CUDA devices: %d\n\n", deviceCount);

    for (int i = 0; i < deviceCount; i++) {
        cudaDeviceProp prop;

        cudaGetDeviceProperties(&prop, i);

        printf("Device %d\n", i);
        printf("-----------------------------\n");
        printf("Device Name: %s\n", prop.name);
        printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
        printf("Total Global Memory: %zu MB\n",
               prop.totalGlobalMem / (1024 * 1024));
        printf("Shared Memory per Block: %zu KB\n",
               prop.sharedMemPerBlock / 1024);
        printf("Number of SMs: %d\n",
               prop.multiProcessorCount);
        printf("Maximum Threads per Block: %d\n",
               prop.maxThreadsPerBlock);
        printf("Maximum Threads per SM: %d\n",
               prop.maxThreadsPerMultiProcessor);
        printf("Warp Size: %d\n",
               prop.warpSize);
        printf("Clock Rate: %.2f GHz\n",
               prop.clockRate / 1000000.0);
        printf("Total Constant Memory: %zu KB\n",
               prop.totalConstMem / 1024);
        printf("Maximum Grid Dimensions: %d x %d x %d\n",
               prop.maxGridSize[0],
               prop.maxGridSize[1],
               prop.maxGridSize[2]);
        printf("Maximum Block Dimensions: %d x %d x %d\n",
               prop.maxThreadsDim[0],
               prop.maxThreadsDim[1],
               prop.maxThreadsDim[2]);
        printf("\n");
    }

    return 0;
}
