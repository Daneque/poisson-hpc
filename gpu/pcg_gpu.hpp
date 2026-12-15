#pragma once
#include "operator_mpi.hpp"
#include "pcg.hpp"

namespace poisson {
struct GpuTimes {
    double init = 0, apply = 0, update = 0, direction = 0;
    double recover = 0, residual = 0, halo_d2h = 0, halo_h2d = 0;
    double halo_mpi = 0, allreduce = 0, finish = 0;
};
PCGResult solve_pcg_gpu(const MpiPoissonSystem&, const std::vector<double>&,
                        const PCGOptions& = {}, GpuTimes* = nullptr);
PCGResult solve_pcg_gpu(const MpiPoissonSystem&, const PCGOptions& = {},
                        GpuTimes* = nullptr);
}
