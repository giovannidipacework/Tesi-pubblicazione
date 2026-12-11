#ifndef SGEMM_UTILS_H
#define SGEMM_UTILS_H

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

inline void init_input(float *data, std::size_t element_count)
{
    for (std::size_t i = 0; i < element_count; ++i)
        data[i] = rand() / (float)RAND_MAX;
}

inline void init_box_blur(float *filter, int filter_size)
{
    const float weight = 1.0f / (filter_size * filter_size);
    for (int i = 0; i < filter_size * filter_size; ++i)
        filter[i] = weight;
}

inline void init_gaussian_filter(float* h_filter, int filter_size)
{
    float blur_kernel_sigma = 2.;

    float sum_filter = 0.f; //for normalization
    for (int row = -filter_size / 2; row <= filter_size / 2; row++)
    {
        for (int col = -filter_size / 2; col <= filter_size / 2; col++)
        {
            float filterValue = expf(-(float)(col * col + row * row) / (2.f * blur_kernel_sigma * blur_kernel_sigma));
            h_filter[(row + filter_size / 2) * filter_size + col + filter_size / 2] = filterValue;
            sum_filter += filterValue;
        }
    }

    // normalization
    float normalizationFactor = 1.f / sum_filter;
    for (int row = -filter_size / 2; row <= filter_size / 2; row++)
        for (int col = -filter_size / 2; col <= filter_size / 2; col++)
            h_filter[(row + filter_size / 2) * filter_size + col + filter_size / 2] *= normalizationFactor;
}

static void compute_reference(
    const float* input,
    const float* filter,
    float* reference,
    int num_row,
    int num_col,
    int filter_size)
{
    const int radius = filter_size / 2;

    for (int row = 0; row < num_row; ++row) {
        for (int col = 0; col < num_col; ++col) {
            double sum = 0.0;

            for (int fr = 0; fr < filter_size; ++fr) {
                for (int fc = 0; fc < filter_size; ++fc) {
                    const int input_row = row + fr - radius;
                    const int input_col = col + fc - radius;

                    if (input_row >= 0 && input_row < num_row &&
                        input_col >= 0 && input_col < num_col) {
                        sum += static_cast<double>(
                            input[input_row * num_col + input_col]) *
                            filter[fr * filter_size + fc];
                    }
                }
            }

            reference[row * num_col + col] = static_cast<float>(sum);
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