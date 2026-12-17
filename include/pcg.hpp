#pragma once

#include "operator.hpp"

#include <cstddef>
#include <functional>
#include <vector>

namespace poisson {

struct PCGOptions {
    double update_tolerance = 1e-13;
    std::size_t max_iterations = 10000;
    bool functional_control = true;
    std::size_t test_reverse_step_at = 0;
};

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
    std::size_t accepted_iterations = 0;
    std::size_t functional_checks = 0;
    std::size_t functional_rejections = 0;
    std::size_t functional_restarts = 0;

    double initial_residual_norm = 0.0;
    double final_residual_norm = 0.0;
    double relative_residual = 0.0;
    double final_update_norm_e = 0.0;
    std::size_t iteration_limit = 0;
    bool converged = false;
    StopReason stop_reason = StopReason::IterationLimit;
};

using PCGObserver = std::function<void(std::size_t iteration,
    const std::vector<double>& solution, const std::vector<double>& recursive_residual,
    double update_norm_e)>;

[[nodiscard]] PCGResult solve_pcg_serial(
    const PoissonSystem& system,
    const std::vector<double>& rhs,
    const PCGOptions& options = {},
    const PCGObserver& observer = {}
);

[[nodiscard]] PCGResult solve_pcg_serial(
    const PoissonSystem& system,
    const PCGOptions& options = {},
    const PCGObserver& observer = {}
);

}
