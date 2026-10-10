
#pragma once

#include "operator.hpp"

#include <cstddef>
#include <vector>

namespace poisson {

struct PCGOptions {
    double relative_tolerance = 1e-8;
    std::size_t max_iterations = 10000;
};

struct PCGResult {
    std::vector<double> solution;
    std::size_t iterations = 0;
    double initial_residual_norm = 0.0;
    double final_residual_norm = 0.0;
    double relative_residual = 0.0;
    bool converged = false;
};

// Jacobi-preconditioned conjugate gradients for the SPD interior system.
// Starts from the zero vector. Boundary values are always zero.
// The returned residual is evaluated explicitly as rhs - A*solution.
// The rhs argument allows manufactured-solution tests.
[[nodiscard]] PCGResult solve_pcg_serial(
    const PoissonSystem& system,
    const std::vector<double>& rhs,
    const PCGOptions& options = {}
);

// Solve the actual discretized Poisson problem, using system.rhs().
[[nodiscard]] PCGResult solve_pcg_serial(
    const PoissonSystem& system,
    const PCGOptions& options = {}
);

}
