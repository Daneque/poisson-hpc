#pragma once
#include "operator_hybrid.hpp"
#include "pcg.hpp"

namespace poisson {
// Collective across ranks. Call from the MPI-initializing thread, outside an
// OpenMP team. All ranks must supply identical PCGOptions. Optional threads_used
// receives the actual size of this rank's persistent team (not the OMP limit).
[[nodiscard]] PCGResult solve_pcg_hybrid(const MpiPoissonSystem& system,
    const std::vector<double>& rhs, const PCGOptions& options = {},
    int* threads_used = nullptr);
[[nodiscard]] PCGResult solve_pcg_hybrid(const MpiPoissonSystem& system,
    const PCGOptions& options = {}, int* threads_used = nullptr);
}
