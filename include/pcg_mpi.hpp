#pragma once

#include "operator_mpi.hpp"
#include "pcg.hpp"

#include <vector>

namespace poisson {

// Collective solve; PCGOptions (including test injection, if used) must be
// identical on every rank. Functional control mismatch is checked at entry.

[[nodiscard]] PCGResult solve_pcg_mpi(
    const MpiPoissonSystem& system,
    const std::vector<double>& rhs,
    const PCGOptions& options = {}
);

[[nodiscard]] PCGResult solve_pcg_mpi(
    const MpiPoissonSystem& system,
    const PCGOptions& options = {}
);

}
