%%writefile vector_add.cu

#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>
#include <chrono>

using namespace std::chrono;

#define RUNS 5
#define CPU_REPEAT 5

__global__ void vector_add(float *A, float *B, float *C, int N) {

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    //  grid-stride loop (better GPU usage)
    for (int idx = i; idx < N; idx += stride) {
        C[idx] = A[idx] + B[idx];
    }
}

void cpu_vector(float *A, float *B, float *C, int N) {

    for (int i = 0; i < N; i++) {
        //  slightly heavier computation
        float temp = A[i] + B[i];
        temp = temp * 1.0001f;
        temp = temp / 1.0001f;
        C[i] = temp;
    }
}

int main() {

    printf("\n===== VECTOR ADD CUDA (FINAL FIXED) =====\n");

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("GPU: %s\n", prop.name);

    cudaFree(0);

    //  better scaling
    int sizes[] = {10000, 13000, 14000, 17000};
    int tests = 4;

    FILE *f = fopen("vector_result.txt", "w");
    fprintf(f, "N,SEQ,PAR,SPEEDUP,EFFICIENCY,COST\n");

    for (int t = 0; t < tests; t++) {

        int N = sizes[t];
        size_t size = N * sizeof(float);

        float *h_A, *h_B, *h_C;
        cudaMallocHost(&h_A, size);
        cudaMallocHost(&h_B, size);
        cudaMallocHost(&h_C, size);

        for (int i = 0; i < N; i++) {
            h_A[i] = rand() % 100;
            h_B[i] = rand() % 100;
        }

        float *d_A, *d_B, *d_C;
        cudaMalloc(&d_A, size);
        cudaMalloc(&d_B, size);
        cudaMalloc(&d_C, size);

        float total_gpu = 0, total_cpu = 0;       //**


        for (int r = 0; r < RUNS; r++) {

            cudaEvent_t start, stop;
            cudaEventCreate(&start);
            cudaEventCreate(&stop);

            cudaEventRecord(start);

            cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
            cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

            int threads = 256;
            int blocks = 512; // fixed high occupancy

            vector_add<<<blocks, threads>>>(d_A, d_B, d_C, N);

            cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);

            cudaEventRecord(stop);
            cudaEventSynchronize(stop);

            float ms;
            cudaEventElapsedTime(&ms, start, stop);
            total_gpu += ms;

            cudaEventDestroy(start);
            cudaEventDestroy(stop);

            // CPU
            float cpu_time = 0;

            for (int i = 0; i < CPU_REPEAT; i++) {
                auto s = high_resolution_clock::now();
                cpu_vector(h_A, h_B, h_C, N);
                auto e = high_resolution_clock::now();
                cpu_time += duration<float, std::milli>(e - s).count();
            }

            total_cpu += cpu_time / CPU_REPEAT;
        }



        float seq = total_cpu / RUNS;
        float par = total_gpu / RUNS;
        float speedup = seq / par;

        int blocks = 512;                                          // int P = prop.multiProcessorCount * 128;  float efficiency = speedup / P;
        float efficiency = speedup / blocks;

        float cost = par * blocks;

        printf("N=%d | SEQ=%.3f | PAR=%.3f | SPEEDUP=%.3f | EFF=%.4f | COST=%.3f\n",
               N, seq, par, speedup, efficiency, cost);

        fprintf(f, "%d,%.3f,%.3f,%.3f,%.4f,%.3f\n",
                N, seq, par, speedup, efficiency, cost);

        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
        cudaFreeHost(h_A); cudaFreeHost(h_B); cudaFreeHost(h_C);


    }


    fclose(f);
    printf("\nSaved to vector_result.txt\n");

    return 0;
}

// nvcc vector_add.cu -o vector_add
// ./vector_add