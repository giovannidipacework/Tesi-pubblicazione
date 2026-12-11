#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include <cstring>

#include "SGEMM_Utils.h"

////////////////////////////////////////////////////////////////////////////////
//! Compute reference data set matrix multiply on GPU
//! C = alpha * A * B + beta * C
//! @param A          matrix A as provided to device
//! @param B          matrix B as provided to device
//! @param C          matrix C as provided to device
//! @param N          height of matrix A and matrix C
//! @param M          width of matrix B and matrix C
//! @param K          width of matrix A and height of matrix C
//! @param alpha      scala value for matrix multiplication
//! @param beta       scala value for matrix summation with C
////////////////////////////////////////////////////////////////////////////////

using Sgemm = void (*)(const float *, const float *, float *, int, int, int, float, float);

void sequential_sgemm(const float *A, const float *B, float *C, int N, int M, int K, float alpha, float beta)
{
    for (int row = 0; row < N; ++row) {
        for (int col = 0; col < M; ++col) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k)
                sum += A[row * K + k] * B[k * M + col];
            C[row * M + col] = alpha * sum + beta * C[row * M + col];
        }
    }
}

void parallel_sgemm(const float *A, const float *B, float *C, int N, int M, int K, float alpha, float beta)
{
    #pragma omp parallel for
    for (int row = 0; row < N; ++row) {
        for (int col = 0; col < M; ++col) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k)
                sum += A[row * K + k] * B[k * M + col];
            C[row * M + col] = alpha * sum + beta * C[row * M + col];
        }
    }
}

bool sgemm_benchmark(Sgemm sgemm_fn,
                     const float *A, const float *B, float *C, const float *initial_C,
                     const float *reference,
                     int N, int M, int K, float alpha, float beta,
                     const char *label)
{
    const int warmup_iterations = 10;
    const int repetitions = 100;
    const size_t element_count = static_cast<size_t>(N) * M;

    Sgemm volatile sgemm_fn_ptr = sgemm_fn; // Prevent compiler optimization

    for (int i = 0; i < warmup_iterations; ++i) {
        memcpy(C, initial_C, element_count * sizeof(float));
        sgemm_fn_ptr(A, B, C, N, M, K, alpha, beta);
    }

    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repetitions; ++i) {
        memcpy(C, initial_C, element_count * sizeof(float));
        sgemm_fn_ptr(A, B, C, N, M, K, alpha, beta);
    }
    auto end = std::chrono::steady_clock::now();

    const float average_time_ms = std::chrono::duration<float, std::milli>(end - start).count() / repetitions;
    printf("CPU %s time: %.6f\n", label, average_time_ms);

    const bool valid = validate_result(label, C, reference, element_count);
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

	float *A, *B, *C, *initial_C, *reference;
	int N, M, K;
	float alpha = 2.f;
	float beta = 1.f;
	N = M = K = size;

	const size_t a_count = static_cast<size_t>(N) * K;
	const size_t b_count = static_cast<size_t>(K) * M;
	const size_t c_count = static_cast<size_t>(N) * M;
	A = (float *)malloc(a_count * sizeof(float));
	B = (float *)malloc(b_count * sizeof(float));
	C = (float *)malloc(c_count * sizeof(float));
	initial_C = (float *)malloc(c_count * sizeof(float));
	reference = (float *)malloc(c_count * sizeof(float));

    srand(2026);
	init_input(A, a_count);
	init_input(B, b_count);
	init_input(C, c_count);
	memcpy(initial_C, C, c_count * sizeof(float));
	compute_reference(A, B, initial_C, reference, N, M, K, alpha, beta);

	bool results_valid = sgemm_benchmark(sequential_sgemm,
	                A, B, C, initial_C,
	                reference,
                    N, M, K, alpha, beta, 
                    "Sequential");
	results_valid &= sgemm_benchmark(parallel_sgemm,
	                A, B, C, initial_C,
	                reference,
                    N, M, K, alpha, beta,
                    "Parallel");

	free(reference);
	free(initial_C);
    free(C);
    free(B);
    free(A);
	return results_valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
