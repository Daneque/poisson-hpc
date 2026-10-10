#pragma once

#include "operator.hpp"

#include <vector>

namespace poisson {

// COLLECTIVE worksharing functions: every thread in an existing OpenMP
// parallel region must call them in the same order.
// Both vectors have system.vector_size() entries, distinct storage, and
// identically zero boundary slots. The output boundary remains untouched.
// Validation and buffer initialization are performed once by the caller.
void apply_operator_omp_for(const PoissonSystem& system,
                            const std::vector<double>& input,
                            std::vector<double>& output);

// Fused matrix-free application and dot product: output=A*input,
// curvature += input^T output (interior only).
// Caller sets curvature=0 in an omp single region before this call.
void apply_operator_and_dot_omp_for(const PoissonSystem& system,
                                    const std::vector<double>& input,
                                    std::vector<double>& output,
                                    double& curvature);

} // namespace poisson
