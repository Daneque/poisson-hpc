#include "operator_hybrid.hpp"
#include <omp.h>
#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace poisson {
namespace detail {
void require_funneled_main_thread() {
    if (omp_in_parallel()) throw std::invalid_argument("Hybrid API requires the initial thread outside a team");
    int provided = MPI_THREAD_SINGLE, main = 0;
    if (MPI_Query_thread(&provided) != MPI_SUCCESS || provided < MPI_THREAD_FUNNELED ||
        MPI_Is_thread_main(&main) != MPI_SUCCESS || !main)
        throw std::runtime_error("Hybrid requires MPI_THREAD_FUNNELED and the MPI-initializing thread");
}
}
namespace {
void validate(const MpiPoissonSystem& system, const std::vector<double>& input,
              const std::vector<double>& output) {
    detail::require_funneled_main_thread();
    if (input.size() != system.vector_size() || output.size() != system.vector_size() || &input == &output)
        throw std::invalid_argument("Hybrid operator: incorrect vector size or aliasing");
}

template <bool WithDot>
void apply_for(const MpiPoissonSystem& system, std::vector<double>& input,
               std::vector<double>& output, double& curvature) {
    const auto& domain = system.domain();
    const auto& block = domain.block();
    const auto stride = domain.stride();
    const auto* diagonal = system.diagonal().data();
    const auto cx = system.inv_hx2(), cy = system.inv_hy2();
    #pragma omp master
    {
        if constexpr (WithDot) curvature = 0.0;
        // A communication failure cannot safely unwind one thread out of a team.
        try { domain.exchange_halo(input); }
        catch (...) { MPI_Abort(domain.communicator(), 1); std::abort(); }
    }
    #pragma omp barrier
    // Separate compile-time kernels avoid an unnecessary dot on recovery/exit.
    if constexpr (WithDot) {
        #pragma omp for schedule(static) reduction(+:curvature)
        for (int j = 0; j <= block.ny+1; ++j) {
            const auto row = static_cast<std::size_t>(j)*stride;
            if (j == 0 || j == block.ny+1) {
                std::fill_n(output.data()+row, stride, 0.0);
                continue;
            }
            output[row] = output[row+block.nx+1] = 0.0;
            for (int i = 1; i <= block.nx; ++i) {
                const auto k = row+static_cast<std::size_t>(i);
                const double value = diagonal[k]*input[k] - cx*(input[k-1]+input[k+1])
                    - cy*(input[k-stride]+input[k+stride]);
                output[k] = value;
                curvature += input[k]*value;
            }
        }
    } else {
        #pragma omp for schedule(static)
        for (int j = 0; j <= block.ny+1; ++j) {
            const auto row = static_cast<std::size_t>(j)*stride;
            if (j == 0 || j == block.ny+1) {
                std::fill_n(output.data()+row, stride, 0.0);
                continue;
            }
            output[row] = output[row+block.nx+1] = 0.0;
            for (int i = 1; i <= block.nx; ++i) {
                const auto k = row+static_cast<std::size_t>(i);
                output[k] = diagonal[k]*input[k] - cx*(input[k-1]+input[k+1])
                    - cy*(input[k-stride]+input[k+stride]);
            }
        }
    }
}
}
void apply_operator_hybrid_for(const MpiPoissonSystem& s, std::vector<double>& x,
                               std::vector<double>& y) {
    double unused = 0.0;
    apply_for<false>(s,x,y,unused);
}
void apply_operator_and_dot_hybrid_for(const MpiPoissonSystem& s, std::vector<double>& x,
                                       std::vector<double>& y, double& curvature) {
    apply_for<true>(s,x,y,curvature);
}
void apply_operator_hybrid(const MpiPoissonSystem& s, std::vector<double>& x,
                           std::vector<double>& y) {
    validate(s,x,y);
    #pragma omp parallel
    { apply_operator_hybrid_for(s,x,y); }
}
double apply_operator_and_dot_hybrid(const MpiPoissonSystem& s, std::vector<double>& x,
                                    std::vector<double>& y) {
    validate(s,x,y);
    double curvature = 0.0;
    #pragma omp parallel
    { apply_operator_and_dot_hybrid_for(s,x,y,curvature); }
    return curvature;
}
}
