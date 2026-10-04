#include <cstdio>
#include <cstdlib>
#include <cmath>

#include <cuda.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_fp16.h>

using namespace nvcuda;
using namespace wmma;

const int WMMA_M = 16;
const int WMMA_N = 16;
const int WMMA_K = 16;

__global__ void init(half *A, half *B)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < 4096)
    {
    
        A[tid] = (half)((tid % 5) + 1);
        B[tid] = (half)((tid % 7) + 1);
    }
}


__global__ void tensorCoreGemmKernel(
    half *A,
    half *B,
    float *C,
    int M,
    int N,
    int K)
{
   
    int warpId = threadIdx.x / 32;

    if (warpId >= 16)
        return;

    int tileRow = warpId / 4;
    int tileCol = warpId % 4;

    fragment<matrix_a,
             WMMA_M, WMMA_N, WMMA_K,
             half, row_major> aFrag;

    fragment<matrix_b,
             WMMA_M, WMMA_N, WMMA_K,
             half, row_major> bFrag;

    fragment<accumulator,
             WMMA_M, WMMA_N, WMMA_K,
             float> cFrag;

    fill_fragment(cFrag, 0.0f);

    
    for (int kTile = 0; kTile < 4; kTile++)
    {
       
        const half *A_tile =
            A + tileRow * 16 * K + kTile * 16;

        
        const half *B_tile =
            B + kTile * 16 * N + tileCol * 16;

        load_matrix_sync(
            aFrag,
            A_tile,
            K
        );

        load_matrix_sync(
            bFrag,
            B_tile,
            N
        );

        cFrag = cFrag;

        mma_sync(
            cFrag,
            aFrag,
            bFrag,
            cFrag
        );
    }

    float *C_tile =
        C + tileRow * 16 * N + tileCol * 16;

    store_matrix_sync(
        C_tile,
        cFrag,
        N,
        mem_row_major
    );
}


int main()
{
    const int M = 64;
    const int N = 64;
    const int K = 64;

    const int SIZE_A = M * K;
    const int SIZE_B = K * N;
    const int SIZE_C = M * N;

    half *devA;
    half *devB;
    float *devC;

    float *hostC;

    cudaMalloc(
        &devA,
        SIZE_A * sizeof(half)
    );

    cudaMalloc(
        &devB,
        SIZE_B * sizeof(half)
    );

    cudaMalloc(
        &devC,
        SIZE_C * sizeof(float)
    );

    hostC = (float *)malloc(
        SIZE_C * sizeof(float)
    );

    
    init<<<4, 1024>>>(devA, devB);

    cudaError_t err = cudaGetLastError();

    if (err != cudaSuccess)
    {
        printf(
            "Init kernel error: %s\n",
            cudaGetErrorString(err)
        );
        return 1;
    }

    cudaDeviceSynchronize();


    cudaEvent_t start;
    cudaEvent_t stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    
    tensorCoreGemmKernel<<<1, 512>>>(
        devA,
        devB,
        devC,
        M,
        N,
        K
    );

    cudaEventRecord(stop);

    cudaEventSynchronize(stop);

    float elapsedTime;

    cudaEventElapsedTime(
        &elapsedTime,
        start,
        stop
    );

    printf(
        "Tensor Core kernel execution time: %f ms\n",
        elapsedTime
    );

  
    err = cudaGetLastError();

    if (err != cudaSuccess)
    {
        printf(
            "Kernel error: %s\n",
            cudaGetErrorString(err)
        );
        return 1;
    }

    cudaMemcpy(
        hostC,
        devC,
        SIZE_C * sizeof(float),
        cudaMemcpyDeviceToHost
    );

    float maxError = 0.0f;

    for (int row = 0; row < M; row++)
    {
        for (int col = 0; col < N; col++)
        {
            float expected = 0.0f;

            for (int k = 0; k < K; k++)
            {
                float a =
                    (float)((row * K + k) % 5 + 1);

                float b =
                    (float)((k * N + col) % 7 + 1);

                expected += a * b;
            }

            float actual =
                hostC[row * N + col];

            float error =
                fabs(actual - expected);

            if (error > maxError)
                maxError = error;
        }
    }

    printf(
        "Maximum error = %f\n",
        maxError
    );

    if (maxError < 0.001f)
    {
        printf("RESULT: PASS\n");
    }
    else
    {
        printf("RESULT: FAIL\n");
    }

    
    printf("\nSample output values:\n");

    printf(
        "C[0][0]   = %f\n",
        hostC[0]
    );

    printf(
        "C[0][1]   = %f\n",
        hostC[1]
    );

    printf(
        "C[15][15] = %f\n",
        hostC[15 * 64 + 15]
    );

    printf(
        "C[32][32] = %f\n",
        hostC[32 * 64 + 32]
    );

    printf(
        "C[63][63] = %f\n",
        hostC[63 * 64 + 63]
    );

    cudaFree(devA);
    cudaFree(devB);
    cudaFree(devC);

    free(hostC);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}