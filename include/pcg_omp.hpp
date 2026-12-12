#pragma once

#include "pcg.hpp"

namespace poisson {

// Optimized OpenMP PCG: one persistent team, static scheduling,
// fused stencil/dot and vector operations, final true residual for diagnostics and exact-solution verification.
[[nodiscard]] PCGResult solve_pcg_omp(
    const PoissonSystem& system,
    const std::vector<double>& rhs,
    const PCGOptions& options = {}
);

[[nodiscard]] PCGResult solve_pcg_omp(
    const PoissonSystem& system,
    const PCGOptions& options = {}
);

} // namespace poisson
