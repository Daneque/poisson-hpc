#pragma once
#include "operator_mpi.hpp"
#include "pcg.hpp"

namespace poisson {
struct GpuTimes {
    double init = 0, apply = 0, update = 0, direction = 0;
    double recover = 0, residual = 0, halo_d2h = 0, halo_h2d = 0;
    double halo_mpi = 0, allreduce = 0, finish = 0;
    double apply_kernel=0, update_kernel=0, recover_kernel=0, residual_kernel=0;
    double direction_kernel=0, reduction_kernel=0, scalar_d2h=0;
    double initial_h2d=0, solution_d2h=0, cleanup=0;
    double initial_recover=0, restart_inclusive=0, final_check=0;
    double allocated_bytes=0, used_bytes=0, total_bytes=0;
};
PCGResult solve_pcg_gpu(const MpiPoissonSystem&, const std::vector<double>&,
                        const PCGOptions& = {}, GpuTimes* = nullptr);
PCGResult solve_pcg_gpu(const MpiPoissonSystem&, const PCGOptions& = {},
                        GpuTimes* = nullptr);
}
