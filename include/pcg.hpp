#pragma once

#include "operator.hpp"

#include <cstddef>
#include <vector>

namespace poisson {

struct PCGOptions {
    // Absolute stopping tolerance delta for ||x(k+1)-x(k)||_E.
    // The weighted norm is sqrt(hx*hy * sum over interior of step^2).
    double update_tolerance = 1e-13;
    std::size_t max_iterations = 10000;
};

struct PCGResult {
    std::vector<double> solution;
    std::size_t iterations = 0;
    double initial_residual_norm = 0.0;
    double final_residual_norm = 0.0;
    double relative_residual = 0.0; // Diagnostic only; never used to stop/restart PCG.
    double final_update_norm_e = 0.0; // Last ||x(k+1)-x(k)||_E.
    std::size_t iteration_limit = 0; // min(user limit, number of unknowns).
    bool converged = false;
};

// Jacobi-preconditioned conjugate gradients for the SPD interior system.
// Starts from the zero vector. Boundary values are always zero.
// Stops ONLY on ||x(k+1)-x(k)||_E < delta or the iteration cap.
// The returned true residual is evaluated AFTER solving as rhs - A*solution.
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

} // namespace poisson
