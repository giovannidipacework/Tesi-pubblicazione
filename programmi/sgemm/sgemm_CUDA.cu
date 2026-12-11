#include <stdio.h>
#include <math.h>

#include "cuda_runtime.h"

#include "sgemm_CUDA.cuh"
#include "SGEMM_Utils.h"
#define PRINT_MATRIX 0

////////////////////////////////////////////////////////////////////////////////
//! Compute reference data set matrix multiply on GPU
//! C = alpha * A * B + beta * C
//! @param A          matrix A as provided to device N×K
//! @param B          matrix B as provided to device K×M
//! @param C          matrix C as provided to device N×M
//! @param N          height of matrix A and matrix C
//! @param M          width of matrix B and matrix C
//! @param K          width of matrix A and height of matrix C
//! @param alpha      scala value for matrix multiplication
//! @param beta       scala value for matrix summation with C
////////////////////////////////////////////////////////////////////////////////

using Sgemm = void (*)(const float *, const float *, float *, int, int, int, float, float);

bool sgemm_gpu_benchmark(
	Sgemm sgemm_fn,
	const char *name,
	const float *A, const float *B, float *C,
	const float *reference,
	int N, int M, int K,
	float alpha, float beta,
	cudaEvent_t start_event, cudaEvent_t stop_event)
{
    const int warmup_iterations = 10;
    const int repetitions = 100;

#if (PRINT_MATRIX)
	print_matrix(A, K, N, "A");
	print_matrix(B, M, K, "B");
	print_matrix(C, M, N, "C");
	printf("alpha:%f beta:%f \n", alpha, beta);
#endif

	const size_t c_count = static_cast<size_t>(N) * M;
    float *result = (float *)malloc(c_count * sizeof(float));
	if (result == NULL)
	{
		fprintf(stderr, "Unable to allocate SGEMM result buffer\n");
		return false;
	}
    float *device_A, *device_B, *device_C;
    cudaMalloc((void **)&device_A, N * K * sizeof(float));
    cudaMalloc((void **)&device_B, K * M * sizeof(float));
	cudaMalloc((void **)&device_C, N * M * sizeof(float));

    cudaMemcpy(device_A, A, N * K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(device_B, B, K * M * sizeof(float), cudaMemcpyHostToDevice);
	cudaMemcpy(device_C, C, N * M * sizeof(float), cudaMemcpyHostToDevice);

    for (int i = 0; i < warmup_iterations; ++i)
    {
		cudaMemcpy(device_C, C, N * M * sizeof(float), cudaMemcpyHostToDevice);
        sgemm_fn(device_A, device_B, device_C, N, M, K, alpha, beta);
    }
    cudaDeviceSynchronize();

    float total_time_ms = 0.0f;
    for (int i = 0; i < repetitions; ++i)
    {
		cudaMemcpy(device_C, C, N * M * sizeof(float), cudaMemcpyHostToDevice);
        cudaEventRecord(start_event);
        sgemm_fn(device_A, device_B, device_C, N, M, K, alpha, beta);
        cudaEventRecord(stop_event);
        cudaEventSynchronize(stop_event);

        float iteration_time_ms = 0.0f;
        cudaEventElapsedTime(&iteration_time_ms, start_event, stop_event);
        total_time_ms += iteration_time_ms;
    }
    cudaDeviceSynchronize();
    cudaMemcpy(result, device_C, c_count * sizeof(float), cudaMemcpyDeviceToHost);

    float average_time_ms = total_time_ms / repetitions;
#if(PRINT_MATRIX)
	print_matrix(result, M, N, "result");
#endif

	printf("%s kernel time: %.6f\n", name, average_time_ms);

	cudaFree(device_A);
	cudaFree(device_B);
	cudaFree(device_C);
	const bool valid = validate_result(name, result, reference, c_count);
	free(result);
	return valid;
}

int main(int argc, char *argv[])
{
    int size = 1U << 8;
    if (argc > 1)
    {
        int exponent = atoi(argv[1]);
        if (exponent < 0 || exponent >= 31)
        {
            fprintf(stderr, "L'esponente deve essere tra 0 e 30\n");
            return EXIT_FAILURE;
        }
        size = 1U << exponent;
    }

	int N, M, K;
	float alpha = 2.f;
	float beta = 1.f;
	N = M = K = size;

	const size_t a_count = static_cast<size_t>(N) * K;
	const size_t b_count = static_cast<size_t>(K) * M;
	const size_t c_count = static_cast<size_t>(N) * M;
	float *A = (float *)malloc(a_count * sizeof(float));
	float *B = (float *)malloc(b_count * sizeof(float));
	float *C = (float *)malloc(c_count * sizeof(float));
	float *reference = (float *)malloc(c_count * sizeof(float));

    cudaEvent_t start_event;
    cudaEvent_t stop_event;

    srand(2026);
    init_input(A, a_count);
    init_input(B, b_count);
    init_input(C, c_count);
	compute_reference(A, B, C, reference, N, M, K, alpha, beta);
	
    cudaEventCreate(&start_event);
    cudaEventCreate(&stop_event);

	bool results_valid = sgemm_gpu_benchmark(
		sgemm_gpu, "SGEMM GPU",
		A, B, C,
		reference,
		N, M, K, alpha, beta,
		start_event, stop_event);

	results_valid &= sgemm_gpu_benchmark(
		sgemm_gpu_tiling, "SGEMM GPU TILING",
		A, B, C,
		reference,
		N, M, K, alpha, beta,
		start_event, stop_event);

	results_valid &= sgemm_gpu_benchmark(
		sgemm_gpu_cuda_tile_32x32x16, "SGEMM CUDA TILE 32x32x16",
		A, B, C,
		reference,
		N, M, K, alpha, beta,
		start_event, stop_event);

	results_valid &= sgemm_gpu_benchmark(
		sgemm_gpu_cuda_tile_64x64x16, "SGEMM CUDA TILE 64x64x16",
		A, B, C,
		reference,
		N, M, K, alpha, beta,
		start_event, stop_event);

	cudaEventDestroy(start_event);
	cudaEventDestroy(stop_event);
	free(reference);
	free(A);
	free(B);
	free(C);

	return results_valid ? EXIT_SUCCESS : EXIT_FAILURE;
}