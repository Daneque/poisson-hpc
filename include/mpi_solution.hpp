#pragma once

#include "mpi_domain.hpp"

#include <vector>

namespace poisson {

[[nodiscard]] std::vector<double> gather_mpi_solution(
    const MpiDomain& domain,
    const std::vector<double>& local_solution,
    int root = 0);

}
