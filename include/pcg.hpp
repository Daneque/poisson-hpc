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

// Numerical breakdowns still throw std::runtime_error (as before).
enum class StopReason { UpdateTolerance, ExactSolution, IterationLimit };

inline const char* stop_reason_name(StopReason reason) noexcept {
    switch (reason) {
        case StopReason::UpdateTolerance: return "update_tolerance";
        case StopReason::ExactSolution: return "exact_solution";
        case StopReason::IterationLimit: return "iteration_limit";
    }
    return "unknown";
}

struct PCGResult {
    std::vector<double> solution;
    std::size_t iterations = 0;
    double initial_residual_norm = 0.0;
    double final_residual_norm = 0.0;
    double relative_residual = 0.0; // Diagnostic; not compared with a stopping tolerance.
    double final_update_norm_e = 0.0; // Last ||x(k+1)-x(k)||_E.
    std::size_t iteration_limit = 0; // min(user limit, number of unknowns).
    bool converged = false;
    StopReason stop_reason = StopReason::IterationLimit;
};

// Jacobi-preconditioned conjugate gradients for the SPD interior system.
// Starts from the zero vector. Boundary values are always zero.
// Stops on ||x(k+1)-x(k)||_E < delta, confirmed exact solution, or the cap.
// A zero preconditioned residual is confirmed componentwise using rhs - A*x.
// No positive residual tolerance is used as a stopping criterion.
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
