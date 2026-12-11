#include <stdio.h>
#include <stdlib.h>
#include <chrono>

#include <cuda_runtime.h>

#include "Parallel_Reduction_Kernels.cuh"
#include "Reduction_Utils.h"

using SharedReduction = void (*)(const float *, float *, float *, int, unsigned int, unsigned int, const float **);

bool parallel_reduction_shared_benchmark(
    SharedReduction reduce,
    const char *name,
    const float *input,
    float *partial_a, float *partial_b,
    int n_threads,
    unsigned int size,
    unsigned int grid_blocks,
    double reference)
{
    const int warmup_iterations = 10;
    const int repetitions = 100;
    const float *device_result = input;

    float result = 0.0f;

    float *device_input_data = NULL;
    cudaMalloc((void **)&device_input_data, size * sizeof(float));

    for (int i = 0; i < warmup_iterations; ++i)
    {
        cudaMemcpy(device_input_data, input, size * sizeof(float), cudaMemcpyHostToDevice);
        reduce(device_input_data, partial_a, partial_b, n_threads, size, grid_blocks, &device_result);
    }
    cudaDeviceSynchronize();

    float total_time_ms = 0.0f;
    for (int i = 0; i < repetitions; ++i)
    {
        const auto start = std::chrono::steady_clock::now();

        cudaMemcpy(device_input_data, input, size * sizeof(float), cudaMemcpyHostToDevice);
        reduce(device_input_data, partial_a, partial_b, n_threads, size, grid_blocks, &device_result);
        cudaMemcpy(&result, device_result, sizeof(float), cudaMemcpyDeviceToHost);
        
        const auto stop = std::chrono::steady_clock::now();

        total_time_ms += std::chrono::duration<double, std::milli>(stop - start).count();
    }
    cudaDeviceSynchronize();
    cudaFree(device_input_data);

    float average_time_ms = total_time_ms / repetitions;
    printf("%s End-to-end time: %.6f\n", name, average_time_ms);
    return validate_result(name, result, reference);
}

int main(int argc, char *argv[])
{
    unsigned int size = 1U << 24;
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
    const int n_threads = 256;
    const size_t data_bytes = size * sizeof(float);
    const unsigned int partial_count = (size + n_threads - 1) / n_threads;
    const size_t partial_bytes = partial_count * sizeof(float);

    float *host_input_data = (float *)malloc(data_bytes);
    float *device_partial_a = NULL;
    float *device_partial_b = NULL;

    srand(2026);
    init_input(host_input_data, size);
    const double reference = calc_reference(host_input_data, size);

    cudaMalloc((void **)&device_partial_a, partial_bytes);
    cudaMalloc((void **)&device_partial_b, partial_bytes);

    const unsigned int io_blocks = parallel_reduction_occupancy_blocks( parallel_reduction_shared_i_o_kernel, n_threads, size);

    bool result_valid = parallel_reduction_shared_benchmark(
        parallel_reduction_shared_i_o, "Shared I/O",
        host_input_data, device_partial_a, device_partial_b,
        n_threads, size, io_blocks, reference);

    cudaFree(device_partial_b);
    cudaFree(device_partial_a);
    free(host_input_data);

    return result_valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
