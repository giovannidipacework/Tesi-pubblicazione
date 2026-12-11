#include <stdio.h>
#include <stdlib.h>

#include <cuda_runtime.h>

#include "Parallel_Reduction_Kernels.cuh"
#include "Reduction_Utils.h"

using GlobalReduction = void (*)(float *, int, unsigned int);
using SharedReduction = void (*)(const float *, float *, float *, int, unsigned int, unsigned int, const float **);
using TileReduction = const float* (*)(const float *, float *, float *, unsigned int);

bool parallel_reduction_global_benchmark(
    GlobalReduction reduce, 
    const char *name,
    const float *input, 
    float *working_data,
    int n_threads, 
    unsigned int size,
    double reference,
    cudaEvent_t start_event, cudaEvent_t stop_event)
{
    const int warmup_iterations = 10;
    const int repetitions = 100;
    const size_t data_bytes = size * sizeof(float);

    float result = 0.0f;

    for (int i = 0; i < warmup_iterations; ++i)
    {
        cudaMemcpy(working_data, input, data_bytes, cudaMemcpyDeviceToDevice);
        reduce(working_data, n_threads, size);
    }
    cudaDeviceSynchronize();

    float total_time_ms = 0.0f;
    for (int i = 0; i < repetitions; ++i)
    {
        cudaMemcpy(working_data, input, data_bytes, cudaMemcpyDeviceToDevice);
        cudaEventRecord(start_event);
        reduce(working_data, n_threads, size);
        cudaEventRecord(stop_event);
        cudaEventSynchronize(stop_event);

        float iteration_time_ms = 0.0f;
        cudaEventElapsedTime(&iteration_time_ms, start_event, stop_event);
        total_time_ms += iteration_time_ms;
        cudaMemcpy(&result, working_data, sizeof(float), cudaMemcpyDeviceToHost);
    }

    float average_time_ms = total_time_ms / repetitions;
    printf("%s kernel time: %.6f\n", name, average_time_ms);
    return validate_result(name, result, reference);
}

bool parallel_reduction_shared_benchmark(
    SharedReduction reduce,
    const char *name,
    const float *input,
    float *partial_a, float *partial_b,
    int n_threads,
    unsigned int size,
    unsigned int grid_blocks,
    double reference,
    cudaEvent_t start_event, cudaEvent_t stop_event)
{
    const int warmup_iterations = 10;
    const int repetitions = 100;
    const float *device_result = input;

    float result = 0.0f;

    for (int i = 0; i < warmup_iterations; ++i)
        reduce(input, partial_a, partial_b, n_threads, size, grid_blocks, &device_result);
    cudaDeviceSynchronize();

    float total_time_ms = 0.0f;
    for (int i = 0; i < repetitions; ++i)
    {
        cudaEventRecord(start_event);
        reduce(input, partial_a, partial_b, n_threads, size, grid_blocks, &device_result);
        cudaEventRecord(stop_event);
        cudaEventSynchronize(stop_event);

        float iteration_time_ms = 0.0f;
        cudaEventElapsedTime(&iteration_time_ms, start_event, stop_event);
        total_time_ms += iteration_time_ms;
        cudaMemcpy(&result, device_result, sizeof(float), cudaMemcpyDeviceToHost);
    }

    float average_time_ms = total_time_ms / repetitions;
    printf("%s kernel time: %.6f\n", name, average_time_ms);
    return validate_result(name, result, reference);
}

bool reduce_tile_benchmark(
    TileReduction reduce_tiles,
    const char *name,
    const float *input,
    float *partial_a, float *partial_b,
    unsigned int size,
    unsigned int tile_size,
    double reference,
    cudaEvent_t start_event, cudaEvent_t stop_event)
{
    const int warmup_iterations = 10;
    const int repetitions = 100;
    const float *device_result = input;

    float result = 0.0f;

    for (int i = 0; i < warmup_iterations; ++i)
        device_result = reduce_tiles(input, partial_a, partial_b, size);
    cudaDeviceSynchronize();

    float total_time_ms = 0.0f;
    for (int i = 0; i < repetitions; ++i)
    {
        cudaEventRecord(start_event);
        device_result = reduce_tiles(input, partial_a, partial_b, size);
        cudaEventRecord(stop_event);
        cudaEventSynchronize(stop_event);

        float iteration_time_ms = 0.0f;
        cudaEventElapsedTime(&iteration_time_ms, start_event, stop_event);
        total_time_ms += iteration_time_ms;
        cudaMemcpy(&result, device_result, sizeof(float), cudaMemcpyDeviceToHost);
    }

    float average_time_ms = total_time_ms / repetitions;
    printf("%s size %u kernel time: %.6f\n", name, tile_size, average_time_ms);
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
    float *device_input_data = NULL;
    float *device_working_data = NULL;
    float *device_partial_a = NULL;
    float *device_partial_b = NULL;

    cudaEvent_t start_event;
    cudaEvent_t stop_event;

    srand(2026);
    init_input(host_input_data, size);
    const double reference = calc_reference(host_input_data, size);

    cudaMalloc((void **)&device_input_data, data_bytes);
    cudaMalloc((void **)&device_working_data, data_bytes);
    cudaMalloc((void **)&device_partial_a, partial_bytes);
    cudaMalloc((void **)&device_partial_b, partial_bytes);
    cudaMemcpy(device_input_data, host_input_data, data_bytes, cudaMemcpyHostToDevice);
    cudaEventCreate(&start_event);
    cudaEventCreate(&stop_event);

    const unsigned int grid_strided_blocks = parallel_reduction_occupancy_blocks( parallel_reduction_shared_grid_strided_kernel, n_threads, size);
    const unsigned int io_blocks = parallel_reduction_occupancy_blocks( parallel_reduction_shared_i_o_kernel, n_threads, size);
    const unsigned int cooperative_groups_blocks = parallel_reduction_occupancy_blocks( parallel_reduction_shared_cooperative_groups_kernel, n_threads, size);

    bool results_valid = true;
    results_valid &= parallel_reduction_global_benchmark(
        parallel_reduction_global_naive, "Global",
        device_input_data, device_working_data,
        n_threads, size, reference,
        start_event, stop_event);

    results_valid &= parallel_reduction_shared_benchmark(
        parallel_reduction_shared, "Shared",
        device_input_data, device_partial_a,
        device_partial_b, n_threads, size, 0, reference,
        start_event, stop_event);

    results_valid &= parallel_reduction_shared_benchmark(
        parallel_reduction_shared_bitwise, "Shared bitwise",
        device_input_data, device_partial_a,
        device_partial_b, n_threads, size, 0, reference,
        start_event, stop_event);


    results_valid &= parallel_reduction_shared_benchmark(
        parallel_reduction_shared_interleaved, "Shared interleaved",
        device_input_data, device_partial_a,
        device_partial_b, n_threads, size, 0, reference,
        start_event, stop_event);


    results_valid &= parallel_reduction_shared_benchmark(
        parallel_reduction_shared_sequential, "Shared sequential",
        device_input_data, device_partial_a,
        device_partial_b, n_threads, size, 0, reference,
        start_event, stop_event);


    results_valid &= parallel_reduction_shared_benchmark(
        parallel_reduction_shared_grid_strided, "Shared grid-strided",
        device_input_data, device_partial_a,
        device_partial_b, n_threads, size, grid_strided_blocks, reference,
        start_event, stop_event);

    results_valid &= parallel_reduction_shared_benchmark(
        parallel_reduction_shared_i_o, "Shared I/O",
        device_input_data, device_partial_a,device_partial_b,
        n_threads, size, io_blocks,  reference,
        start_event, stop_event);

    results_valid &= parallel_reduction_shared_benchmark(
        parallel_reduction_shared_cooperative_groups,
        "Shared cooperative groups", device_input_data, device_partial_a, device_partial_b,
        n_threads, size,
        cooperative_groups_blocks, reference,
        start_event, stop_event);

    results_valid &= reduce_tile_benchmark(
        reduce_tiles<256>, "CUDA Tile",
        device_input_data, device_partial_a, device_partial_b, size,
        256, reference,
        start_event, stop_event);

    results_valid &= reduce_tile_benchmark(
        reduce_tiles<512>, "CUDA Tile",
        device_input_data, device_partial_a, device_partial_b, size,
        512, reference,
        start_event, stop_event);

    results_valid &= reduce_tile_benchmark(
        reduce_tiles<1024>, "CUDA Tile",
        device_input_data, device_partial_a, device_partial_b, size,
        1024, reference,
        start_event, stop_event);

    results_valid &= reduce_tile_benchmark(
        reduce_tiles<2048>, "CUDA Tile",
        device_input_data, device_partial_a, device_partial_b, size,
        2048, reference,
        start_event, stop_event);

    cudaEventDestroy(stop_event);
    cudaEventDestroy(start_event);
    cudaFree(device_partial_b);
    cudaFree(device_partial_a);
    cudaFree(device_working_data);
    cudaFree(device_input_data);
    free(host_input_data);

    return results_valid ? EXIT_SUCCESS : EXIT_FAILURE;
}
