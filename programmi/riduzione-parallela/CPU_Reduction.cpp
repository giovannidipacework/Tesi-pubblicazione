#include <stdio.h>
#include <stdlib.h>
#include <chrono>

#include "Reduction_Utils.h"

using Reduction = float (*)(float *, int);

float sequential_reduction(float *data, int size)
{
    float sum = 0.0f;
    for (int i = 0; i < size; ++i)
        sum += data[i];
    return sum;
}

float parallel_reduction(float *data, int size)
{
    float sum = 0.0f;
    #pragma omp parallel for reduction(+:sum)
    for (int i = 0; i < size; ++i)
        sum += data[i];
    return sum;
}

void benchmark_reduction(Reduction reduction_fn, float *input_data, int size, const char *label)
{
    const int warmup_iterations = 10;
    const int repetitions = 100;

    Reduction volatile reduction_fn_ptr = reduction_fn; // Prevent compiler optimization

    float result = 0.0f;
    for (int i = 0; i < warmup_iterations; ++i)
        result = reduction_fn_ptr(input_data, size);

    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repetitions; ++i)
        result = reduction_fn_ptr(input_data, size);
    auto end = std::chrono::steady_clock::now();

    const float average_time_ms = std::chrono::duration<float, std::milli>(end - start).count() / repetitions;
    printf("CPU %s time: %.6f\n", label, average_time_ms);
}

int main(int argc, char *argv[])
{
    int size = 1U << 24;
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
    float *input_data = (float *)malloc(size * sizeof(float));

    srand(2026);
    init_input(input_data, size);

    benchmark_reduction(sequential_reduction, input_data, size, "Sequential");
    benchmark_reduction(parallel_reduction, input_data, size, "Parallel");

    free(input_data);
    return 0;
}