#ifndef SGEMM_UTILS_H
#define SGEMM_UTILS_H

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

void print_matrix(const float *matrix, int size_x, int size_y, const char *name)
{
    printf("matrix %s size %dx%d\n", name, size_x, size_y);

    for (int i = 0; i < size_y; ++i) {
        for (int j = 0; j < size_x; ++j)
            printf("%.9g ", matrix[i * size_x + j]);
        printf("\n");
    }
	printf("\n");
}

inline void init_input(float *data, std::size_t element_count)
{
    for (std::size_t i = 0; i < element_count; ++i)
        data[i] = rand() / (float)RAND_MAX;
}

inline void compute_reference(
    const float *A, const float *B, const float *initial_C, float *reference,
    int N, int M, int K, float alpha, float beta)
{
    for (int row = 0; row < N; ++row)
    {
        for (int col = 0; col < M; ++col)
        {
            double sum = 0.0;
            for (int k = 0; k < K; ++k)
                sum += static_cast<double>(A[row * K + k]) * B[k * M + col];

            const std::size_t index = static_cast<std::size_t>(row) * M + col;
            reference[index] = static_cast<float>(
                static_cast<double>(alpha) * sum +
                static_cast<double>(beta) * initial_C[index]);
        }
    }
}

inline bool validate_result(
    const char *name, const float *result, const float *reference,
    std::size_t element_count)
{
    constexpr double absolute_tolerance = 1e-4;
    constexpr double relative_tolerance = 1e-5;

    std::size_t failed_index = element_count;
    double failed_tolerance = 0.0;

    for (std::size_t i = 0; i < element_count; ++i)
    {
        const double actual = result[i];
        const double expected = reference[i];
        const double absolute_error = std::abs(actual - expected);
        const double tolerance =
            absolute_tolerance + relative_tolerance * std::abs(expected);
        if (!std::isfinite(actual) || absolute_error > tolerance)
        {
            failed_index = i;
            failed_tolerance = tolerance;
            break;
        }
    }

    if (failed_index != element_count)
    {
        const double actual = result[failed_index];
        const double expected = reference[failed_index];
        const double absolute_error = std::abs(actual - expected);
        std::fprintf(
            stderr,
            "%s validation: FAIL (index: %zu, reference: %.9g, result: %.9g, "
            "absolute error: %.9g, tolerance: %.9g)\n",
            name, failed_index, expected, actual, absolute_error, failed_tolerance);
        return false;
    }

    return true;
}

#endif
