#pragma once

#include "operator.hpp"

#include <cstddef>
#include <functional>
#include <vector>

namespace poisson {

struct PCGOptions {
    // Absolute stopping tolerance delta for ||x(k+1)-x(k)||_E.
    // The weighted norm is sqrt(hx*hy * sum over interior of step^2).
    double update_tolerance = 1e-13;
    std::size_t max_iterations = 10000;
    bool functional_control = true;
    // Test seam only (not exposed by the CLI). Reverse one trial step to
    // exercise actual detection, rollback and restart.
    std::size_t test_reverse_step_at = 0;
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
    std::size_t iterations = 0; // attempted steps, including rejected trials
    std::size_t accepted_iterations = 0;
    std::size_t functional_checks = 0; // significant growth events (no independent recomputation)
    std::size_t functional_rejections = 0;
    std::size_t functional_restarts = 0; // actual direction resets

    double initial_residual_norm = 0.0;
    double final_residual_norm = 0.0;
    double relative_residual = 0.0; // Diagnostic; not compared with a stopping tolerance.
    double final_update_norm_e = 0.0; // Last accepted ||x(k+1)-x(k)||_E (0 if none).
    std::size_t iteration_limit = 0; // min(user limit, number of unknowns).
    bool converged = false;
    StopReason stop_reason = StopReason::IterationLimit;
};

// Read-only serial diagnostic hook. Called at k=0 and after each completed
// accepted update; rejected trials are omitted, so attempt indices may skip.
// The observer itself never changes stopping decisions.
using PCGObserver = std::function<void(std::size_t iteration,
    const std::vector<double>& solution, const std::vector<double>& recursive_residual,
    double update_norm_e)>;

// Jacobi-preconditioned conjugate gradients for the SPD interior system.
// Starts from the zero vector. Boundary values are always zero.
// Stops on ||x(k+1)-x(k)||_E < delta, confirmed exact solution, or the cap.
// A zero preconditioned residual is confirmed componentwise using rhs - A*x.
// No positive residual tolerance is used as a stopping criterion.
// The rhs argument allows manufactured-solution tests.
[[nodiscard]] PCGResult solve_pcg_serial(
    const PoissonSystem& system,
    const std::vector<double>& rhs,
    const PCGOptions& options = {},
    const PCGObserver& observer = {}
);

// Solve the actual discretized Poisson problem, using system.rhs().
[[nodiscard]] PCGResult solve_pcg_serial(
    const PoissonSystem& system,
    const PCGOptions& options = {},
    const PCGObserver& observer = {}
);

} // namespace poisson
