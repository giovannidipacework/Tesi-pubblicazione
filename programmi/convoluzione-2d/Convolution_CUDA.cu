#include <stdio.h>
#include <stdlib.h>

#include "cuda_runtime.h"

#include "Convolution_CUDA_Kernels.cuh"
#include "Convolution_Utils.h"

using Convolution = void (*)(float*, float*, float*, int, int, int);

static bool convolution_gpu_benchmark(
    Convolution convolution_fn,
    const char* name,
    const float* input,
    const float* filter,
    const float* reference,
    int num_row,
    int num_col,
    int filter_size)
{
    constexpr int warmup_iterations = 10;
    constexpr int repetitions = 100;
    const size_t image_count = static_cast<size_t>(num_row) * num_col;
    const size_t filter_count = static_cast<size_t>(filter_size) * filter_size;
    const size_t image_bytes = image_count * sizeof(float);
    const size_t filter_bytes = filter_count * sizeof(float);

    float* result = static_cast<float*>(malloc(image_bytes));
    float* device_input = nullptr;
    float* device_output = nullptr;
    float* device_filter = nullptr;
    cudaEvent_t start_event = nullptr;
    cudaEvent_t stop_event = nullptr;
    bool success = false;
    float total_time_ms = 0.0f;

    if (result == nullptr) {
        fprintf(stderr, "Unable to allocate convolution result buffer\n");
        return false;
    }

    cudaMalloc(reinterpret_cast<void**>(&device_input), image_bytes);
    cudaMalloc(reinterpret_cast<void**>(&device_output), image_bytes);
    cudaMalloc(reinterpret_cast<void**>(&device_filter), filter_bytes);
    cudaMemcpy(device_input, input, image_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(device_filter, filter, filter_bytes, cudaMemcpyHostToDevice);
    cudaEventCreate(&start_event);
    cudaEventCreate(&stop_event);

    for (int i = 0; i < warmup_iterations; ++i) {
        convolution_fn(
            device_output, device_input, device_filter,
            num_row, num_col, filter_size);
    }
    cudaDeviceSynchronize();

    for (int i = 0; i < repetitions; ++i) {
        cudaEventRecord(start_event);

        convolution_fn(
            device_output, device_input, device_filter,
            num_row, num_col, filter_size);
        cudaEventRecord(stop_event);
        cudaEventSynchronize(stop_event);

        float iteration_time_ms = 0.0f;
        cudaEventElapsedTime(&iteration_time_ms, start_event, stop_event);
        total_time_ms += iteration_time_ms;
    }

    cudaMemcpy(result, device_output, image_bytes, cudaMemcpyDeviceToHost);

    printf("%s kernel time: %.6f ms\n", name, total_time_ms / repetitions);
    success = validate_result(name, result, reference, image_count);

    cudaEventDestroy(stop_event);
    cudaEventDestroy(start_event);
    cudaFree(device_filter);
    cudaFree(device_output);
    cudaFree(device_input);
    free(result);
    return success;
}

int main(int argc, char* argv[])
{
    int size = 1U << 8;
    if (argc > 1) {
        const int exponent = atoi(argv[1]);
        if (exponent < 0 || exponent >= 31) {
            fprintf(stderr, "L'esponente deve essere tra 0 e 30\n");
            return EXIT_FAILURE;
        }
        size = 1U << exponent;
    }

    const int num_row = size;
    const int num_col = size;
    const int filter_size = 3;
    const size_t image_count = static_cast<size_t>(num_row) * num_col;
    const size_t filter_count = static_cast<size_t>(filter_size) * filter_size;

    float* input = static_cast<float*>(malloc(image_count * sizeof(float)));
    float* filter = static_cast<float*>(malloc(filter_count * sizeof(float)));
    float* reference = static_cast<float*>(malloc(image_count * sizeof(float)));

    srand(2026);
    init_input(input, image_count);
    init_gaussian_filter(filter, filter_size);
    compute_reference(input, filter, reference, num_row, num_col, filter_size);

    bool result_valid = convolution_gpu_benchmark(
        convolution_gpu_naive, "Convolution GPU naive",
        input, filter, reference,
        num_row, num_col, filter_size);

    result_valid &= convolution_gpu_benchmark(
        convolution_gpu_constant_mem, "Convolution GPU constant memory",
        input, filter, reference,
        num_row, num_col, filter_size);

    result_valid &= convolution_gpu_benchmark(
        convolution_gpu_tiling, "Convolution GPU tiling",
        input, filter, reference,
        num_row, num_col, filter_size);

    result_valid &= convolution_gpu_benchmark(
        convolution_gpu_cuda_tile, "Convolution CUDA Tile",
        input, filter, reference,
        num_row, num_col, filter_size);

    result_valid &= convolution_gpu_benchmark(
        convolution_gpu_cuda_tile_512, "Convolution CUDA Tile 512",
        input, filter, reference,
        num_row, num_col, filter_size);

    result_valid &= convolution_gpu_benchmark(
        convolution_gpu_cuda_tile_1024, "Convolution CUDA Tile 1024",
        input, filter, reference,
        num_row, num_col, filter_size);

    result_valid &= convolution_gpu_benchmark(
        convolution_gpu_cuda_tile_2048, "Convolution CUDA Tile 2048",
        input, filter, reference,
        num_row, num_col, filter_size);

    free(reference);
    free(filter);
    free(input);

    return result_valid ? EXIT_SUCCESS : EXIT_FAILURE;
}