#pragma once

#include "pcg.hpp"

namespace poisson {

[[nodiscard]] PCGResult solve_pcg_omp(
    const PoissonSystem& system,
    const std::vector<double>& rhs,
    const PCGOptions& options = {}
);

[[nodiscard]] PCGResult solve_pcg_omp(
    const PoissonSystem& system,
    const PCGOptions& options = {}
);

}
