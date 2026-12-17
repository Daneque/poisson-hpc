#pragma once

#include "operator_mpi.hpp"
#include "pcg.hpp"

#include <vector>

namespace poisson {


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
