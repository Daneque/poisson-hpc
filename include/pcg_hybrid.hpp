#pragma once
#include "operator_hybrid.hpp"
#include "pcg.hpp"

namespace poisson {
[[nodiscard]] PCGResult solve_pcg_hybrid(const MpiPoissonSystem& system,
    const std::vector<double>& rhs, const PCGOptions& options = {},
    int* threads_used = nullptr);
[[nodiscard]] PCGResult solve_pcg_hybrid(const MpiPoissonSystem& system,
    const PCGOptions& options = {}, int* threads_used = nullptr);
}
