#include <stdio.h>
#include <stdlib.h>
#include <chrono>

#include "Convolution_Utils.h"

using Convolution = void (*)(float *, float *, float *, int, int, int);

void sequential_convolution(
    float* output, float* input, float* filter,
    int num_row, int num_col, int filter_size)
{
    int radius = filter_size / 2;

    for (int row = 0; row < num_row; ++row) {
        for (int col = 0; col < num_col; ++col) {
            float sum = 0.0f;

            for (int fr = 0; fr < filter_size; ++fr) {
                for (int fc = 0; fc < filter_size; ++fc) {
                    int input_row = row + fr - radius;
                    int input_col = col + fc - radius;

                    if (input_row >= 0 && input_row < num_row &&
                        input_col >= 0 && input_col < num_col)
                        sum += input[input_row * num_col + input_col] * filter[fr * filter_size + fc];
                }
            }

            output[row * num_col + col] = sum;
        }
    }
}

void parallel_convolution(
    float* output, float* input, float* filter,
    int num_row, int num_col, int filter_size)
{
    int radius = filter_size / 2;

#pragma omp parallel for
    for (int row = 0; row < num_row; ++row) {
        for (int col = 0; col < num_col; ++col) {
            float sum = 0.0f;

            for (int fr = 0; fr < filter_size; ++fr) {
                for (int fc = 0; fc < filter_size; ++fc) {
                    int input_row = row + fr - radius;
                    int input_col = col + fc - radius;

                    if (input_row >= 0 && input_row < num_row &&
                        input_col >= 0 && input_col < num_col)
                        sum += input[input_row * num_col + input_col] * filter[fr * filter_size + fc];
                }
            }

            output[row * num_col + col] = sum;
        }
    }
}

void benchmark_convolution(
    Convolution convolution_fn,
    const char *label,
    float* output, float* input, float* filter,
    int num_row, int num_col, int filter_size)
{
    const int warmup_iterations = 10;
    const int repetitions = 100;

    Convolution volatile convolution_fn_ptr = convolution_fn; // Prevent compiler optimization

    for (int i = 0; i < warmup_iterations; ++i)
        convolution_fn_ptr(output, input, filter, num_row, num_col, filter_size);

    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repetitions; ++i)
        convolution_fn_ptr(output, input, filter, num_row, num_col, filter_size);
    auto end = std::chrono::steady_clock::now();

    const float average_time_ms = std::chrono::duration<float, std::milli>(end - start).count() / repetitions;
    printf("CPU %s time: %.6f\n", label, average_time_ms);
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

    float *input, *output, *filter;
    int num_row, num_col;
    const int filter_size = 3;

    num_row = num_col = size;

    input = (float *)malloc(num_row * num_col * sizeof(float));
    output = (float *)malloc(num_row * num_col * sizeof(float));
    filter = (float *)malloc(filter_size * filter_size * sizeof(float));

    if (input == nullptr || output == nullptr || filter == nullptr)
    {
        fprintf(stderr, "Errore durante l'allocazione della memoria\n");
        free(input);
        free(output);
        free(filter);
        return EXIT_FAILURE;
    }

    srand(2026);
    init_input(input, num_row * num_col);

    init_gaussian_filter(filter, filter_size);

    benchmark_convolution(sequential_convolution, "Sequential",  output, input, filter, num_row, num_col, filter_size);
    benchmark_convolution(parallel_convolution, "Parallel", output, input, filter, num_row, num_col, filter_size);

    free(input);
    free(output);
    free(filter);
    return 0;
}