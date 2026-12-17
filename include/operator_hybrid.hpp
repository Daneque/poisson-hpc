#pragma once
#include "operator_mpi.hpp"

namespace poisson {
void apply_operator_hybrid(const MpiPoissonSystem&, std::vector<double>&,
                           std::vector<double>&);
[[nodiscard]] double apply_operator_and_dot_hybrid(const MpiPoissonSystem&,
    std::vector<double>&, std::vector<double>&);

void apply_operator_hybrid_for(const MpiPoissonSystem&, std::vector<double>&,
                               std::vector<double>&);
void apply_operator_and_dot_hybrid_for(const MpiPoissonSystem&, std::vector<double>&,
                                       std::vector<double>&, double& curvature);
namespace detail {
void require_funneled_main_thread();
}
}
