#pragma once

#include "operator.hpp"

#include <vector>

namespace poisson {

void apply_operator_omp_for(const PoissonSystem& system,
                            const std::vector<double>& input,
                            std::vector<double>& output);

void apply_operator_and_dot_omp_for(const PoissonSystem& system,
                                    const std::vector<double>& input,
                                    std::vector<double>& output,
                                    double& curvature);

}
