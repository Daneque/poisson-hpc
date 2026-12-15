#pragma once
#include "operator_mpi.hpp"

namespace poisson {
// Must be entered by the MPI-initializing thread outside an OpenMP team.
// Local output ghosts are zeroed, input ghosts refreshed by the master.
void apply_operator_hybrid(const MpiPoissonSystem&, std::vector<double>&,
                           std::vector<double>&);
[[nodiscard]] double apply_operator_and_dot_hybrid(const MpiPoissonSystem&,
    std::vector<double>&, std::vector<double>&);

// Collective within the persistent OpenMP team; all threads call in the same
// order. Master performs halo exchange and resets the shared local curvature.
// The return barrier of omp for publishes output and the reduction.
void apply_operator_hybrid_for(const MpiPoissonSystem&, std::vector<double>&,
                               std::vector<double>&);
void apply_operator_and_dot_hybrid_for(const MpiPoissonSystem&, std::vector<double>&,
                                       std::vector<double>&, double& curvature);
namespace detail {
// Called outside a team before entering any hybrid API.
void require_funneled_main_thread();
}
}
