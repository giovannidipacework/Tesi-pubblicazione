#ifndef REDUCTION_UTILS_H
#define REDUCTION_UTILS_H

#include <cmath>
#include <stdio.h>
#include <stdlib.h>

inline void init_input(float *data, int size)
{
    for (int i = 0; i < size; ++i)
        data[i] = rand() / (float)RAND_MAX;
}

inline double calc_reference(const float *data, unsigned int size)
{
    double reference = 0.0;
    for (unsigned int i = 0; i < size; ++i)
        reference += static_cast<double>(data[i]);
    return reference;
}

inline bool validate_result(const char *name, float result, double reference)
{
    constexpr double absolute_tolerance = 1e-6;
    constexpr double relative_tolerance = 1e-6;
    const double absolute_error = std::abs(static_cast<double>(result) - reference);
    const double tolerance = absolute_tolerance + relative_tolerance * std::abs(reference);
    const bool valid = std::isfinite(result) && absolute_error <= tolerance;

    if (!valid)
        printf("%s validation: FAIL (reference: %.17g, absolute error: %.9g, tolerance: %.9g)\n",
               name, reference, absolute_error, tolerance);
    return valid;
}

#endif
