#include "pcg_profile.hpp"
#include "pcg_mpi.hpp"
#include "pcg_functional.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace poisson {
namespace {
int timed_allreduce(const void* a,void* b,int n,MPI_Datatype dt,MPI_Op op,MPI_Comm comm){ profiling::Timer t(profiling::Allreduce); return MPI_Allreduce(a,b,n,dt,op,comm); }

void check_mpi(int code, const char* operation) {
    if (code != MPI_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed");
    }
}

double global_sum(const MpiDomain& domain, double local) {
    double global = 0.0;
    check_mpi(timed_allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM,
                            domain.communicator()), "MPI_Allreduce");
    return global;
}

void global_sum_pair(const MpiDomain& domain, const double (&local)[2],
                     double (&global)[2]) {
    check_mpi(timed_allreduce(local, global, 2, MPI_DOUBLE, MPI_SUM,
                            domain.communicator()), "MPI_Allreduce");
}

double local_dot(const MpiDomain& domain,
                 const std::vector<double>& a,
                 const std::vector<double>& b) {
    const auto& block = domain.block();
    const std::size_t stride = domain.stride();
    double sum = 0.0;
    for (int j = 1; j <= block.ny; ++j) {
        const std::size_t row = static_cast<std::size_t>(j) * stride;
        for (int i = 1; i <= block.nx; ++i) {
            const std::size_t k = row + static_cast<std::size_t>(i);
            sum += a[k] * b[k];
        }
    }
    return sum;
}

double local_jacobi(const MpiPoissonSystem& system,
                    const std::vector<double>& r,
                    std::vector<double>& z) {
    const auto& domain = system.domain();
    const auto& block = domain.block();
    const auto& inverse = system.inverse_diagonal();
    const std::size_t stride = domain.stride();
    double rho = 0.0;
    for (int j = 1; j <= block.ny; ++j) {
        const std::size_t row = static_cast<std::size_t>(j) * stride;
        for (int i = 1; i <= block.nx; ++i) {
            const std::size_t k = row + static_cast<std::size_t>(i);
            z[k] = inverse[k] * r[k];
            rho += r[k] * z[k];
        }
    }
    return rho;
}

void validate_inputs(const MpiPoissonSystem& system,
                     const std::vector<double>& rhs,
                     const PCGOptions& options) {
    const auto& domain = system.domain();
    double invalid = (!(options.update_tolerance > 0.0) ||
                      !std::isfinite(options.update_tolerance) ||
                      options.max_iterations == 0 ||
                      (options.test_reverse_step_at && !options.functional_control) ||
                      rhs.size() != system.vector_size()) ? 1.0 : 0.0;
    if (rhs.size() == system.vector_size()) {
        const auto& block = domain.block();
        for (int j = 1; j <= block.ny; ++j) {
            for (int i = 1; i <= block.nx; ++i) {
                if (!std::isfinite(rhs[domain.index(i, j)])) {
                    invalid = 1.0;
                }
            }
        }
    }
    const double local[2] = {invalid, options.functional_control ? 1.0 : 0.0};
    double global[2]{};
    global_sum_pair(domain, local, global);
    if (global[0] != 0.0) {
        throw std::invalid_argument("MPI PCG: invalid tolerance, iteration limit, control or RHS");
    }
    if (global[1] != 0.0 && global[1] != domain.size()) {
        throw std::invalid_argument("MPI PCG: inconsistent functional control across ranks");
    }
}

}

PCGResult solve_pcg_mpi(const MpiPoissonSystem& system,
                        const std::vector<double>& rhs,
                        const PCGOptions& options) {
    profiling::Timer init_timer(profiling::Init);
    const auto& domain = system.domain();
    validate_inputs(system, rhs, options);

    PCGResult result;
    result.solution.assign(system.vector_size(), 0.0);
    const auto& partition = domain.partition();
    const std::size_t unknowns =
        static_cast<std::size_t>(partition.m - 1) * (partition.n - 1);
    result.iteration_limit = std::min(options.max_iterations, unknowns);
    const double cell_area = 1.0 /
        std::sqrt(system.inv_hx2() * system.inv_hy2());

    std::vector<double> r(rhs);
    std::vector<double> z(system.vector_size(), 0.0);
    std::vector<double> p(system.vector_size(), 0.0);
    std::vector<double> q(system.vector_size(), 0.0);

    const double initial_squared_norm = global_sum(domain, local_dot(domain, r, r));
    if (!std::isfinite(initial_squared_norm) || initial_squared_norm < 0.0) {
        throw std::runtime_error("MPI PCG: invalid initial residual norm");
    }
    const double initial_norm = std::sqrt(initial_squared_norm);
    result.initial_residual_norm = initial_norm;
    if (initial_norm == 0.0) {
        double local_nonzero = 0.0;
        const auto& block = domain.block();
        for (int j = 1; j <= block.ny; ++j) {
            for (int i = 1; i <= block.nx; ++i) {
                if (rhs[domain.index(i, j)] != 0.0) local_nonzero = 1.0;
            }
        }
        if (global_sum(domain, local_nonzero) != 0.0) {
            throw std::runtime_error("MPI PCG breakdown: initial residual norm underflow");
        }
        result.converged = true;
        result.stop_reason = StopReason::ExactSolution;
        return result;
    }

    double rho = global_sum(domain, local_jacobi(system, r, z));
    if (!(rho > 0.0) || !std::isfinite(rho)) {
        throw std::runtime_error("MPI PCG breakdown: invalid preconditioned residual");
    }
    p = z;
    bool verify_exact = false;
    const auto& inverse = system.inverse_diagonal();
    const auto& block = domain.block();
    const std::size_t stride = domain.stride();

    const bool control = options.functional_control;
    std::vector<double> candidate(control ? system.vector_size() : 0, 0.0);
    detail::FunctionalValue<double> previous{};
    const double growth_tolerance = detail::functional_relative_tolerance(unknowns);

    init_timer.stop();
    for (std::size_t iter = 0; iter < result.iteration_limit; ++iter) {
        profiling::Timer apply_timer(profiling::Apply);
        const double local_curvature=system.apply_and_dot(p,q);
        apply_timer.stop();
        const double curvature=global_sum(domain,local_curvature);
        if (!(curvature > 0.0) || !std::isfinite(curvature)) {
            throw std::runtime_error("MPI PCG breakdown: non-positive curvature");
        }
        double alpha = rho / curvature;
        if (!(alpha > 0.0) || !std::isfinite(alpha)) {
            throw std::runtime_error("MPI PCG breakdown: invalid step length");
        }

        if (options.test_reverse_step_at == iter + 1) alpha = -alpha;
        auto& trial = control ? candidate : result.solution;
        profiling::Timer update_timer(profiling::Update);
        double local[4]{};
        for (int j = 1; j <= block.ny; ++j) {
            const std::size_t row = static_cast<std::size_t>(j) * stride;
            for (int i = 1; i <= block.nx; ++i) {
                const std::size_t k = row + static_cast<std::size_t>(i);
                const double step = alpha * p[k];
                trial[k] = result.solution[k] + step;
                r[k] -= alpha * q[k];
                z[k] = inverse[k] * r[k];
                local[0] += step * step;
                local[1] += r[k] * z[k];
                if (control) detail::accumulate_recursive(rhs[k], r[k], trial[k],
                    local[2], local[3]);
            }
        }

        update_timer.stop();
        double global[4]{};
        check_mpi(timed_allreduce(local, global, control ? 4 : 2, MPI_DOUBLE, MPI_SUM,
            domain.communicator()), "MPI_Allreduce PCG update");
        const double squared_norm = global[0];
        const double rho_next = global[1];
        if (!std::isfinite(squared_norm) || squared_norm < 0.0) {
            throw std::runtime_error("MPI PCG breakdown: non-finite update norm");
        }
        result.iterations = iter + 1;
        if (control) {
            const detail::FunctionalValue<double> current{global[2], global[3]};
            if (!detail::valid_functional(current))
                throw std::runtime_error("MPI PCG breakdown: non-finite functional");
            if (detail::significant_growth(previous, current, growth_tolerance)) {
                ++result.functional_checks;
                ++result.functional_rejections;
                if (result.iterations >= result.iteration_limit) break;
                profiling::Timer restart_timer(profiling::Restart);
                system.apply(result.solution, q);
                double local_restart[3]{};
                for (int j = 1; j <= block.ny; ++j) {
                    const auto row = static_cast<std::size_t>(j)*stride;
                    for (int i = 1; i <= block.nx; ++i) {
                        const auto k = row + static_cast<std::size_t>(i);
                        r[k] = rhs[k] - q[k];
                        z[k] = inverse[k] * r[k];
                        p[k] = z[k];
                        local_restart[0] += r[k] * z[k];
                        detail::accumulate_recursive(rhs[k], r[k], result.solution[k],
                            local_restart[1], local_restart[2]);
                    }
                }
                double global_restart[3]{};
                check_mpi(timed_allreduce(local_restart, global_restart, 3, MPI_DOUBLE, MPI_SUM,
                    domain.communicator()), "MPI_Allreduce PCG restart");
                rho = global_restart[0];
                previous = {global_restart[1], global_restart[2]};
                if (rho < 0.0 || !std::isfinite(rho) || !detail::valid_functional(previous))
                    throw std::runtime_error("MPI PCG breakdown: invalid restart state");
                if (rho == 0.0) { verify_exact = true; break; }
                ++result.functional_restarts;
                continue;
            }
            result.solution.swap(candidate);
            previous = current;
        }
        ++result.accepted_iterations;
        result.final_update_norm_e = std::sqrt(cell_area * squared_norm);
        if (result.final_update_norm_e < options.update_tolerance) {
            result.converged = true;
            result.stop_reason = StopReason::UpdateTolerance;
            break;
        }

        if (rho_next < 0.0 || !std::isfinite(rho_next)) {
            throw std::runtime_error("MPI PCG breakdown: invalid preconditioned residual");
        }
        if (rho_next == 0.0) {
            verify_exact = true;
            break;
        }
        if (result.iterations >= result.iteration_limit) break;
        const double beta = rho_next / rho;
        if (!std::isfinite(beta) || beta < 0.0) {
            throw std::runtime_error("MPI PCG breakdown: invalid beta");
        }
        profiling::Timer dir_timer(profiling::Direction);
        for (int j = 1; j <= block.ny; ++j) {
            const std::size_t row = static_cast<std::size_t>(j) * stride;
            for (int i = 1; i <= block.nx; ++i) {
                const std::size_t k = row + static_cast<std::size_t>(i);
                p[k] = z[k] + beta * p[k];
            }
        }
        dir_timer.stop();
        rho = rho_next;
    }

    profiling::Timer residual_timer(profiling::Residual);
    system.apply(result.solution, q);
    double local_residual[2] = {0.0, 0.0};
    for (int j = 1; j <= block.ny; ++j) {
        const std::size_t row = static_cast<std::size_t>(j) * stride;
        for (int i = 1; i <= block.nx; ++i) {
            const std::size_t k = row + static_cast<std::size_t>(i);
            r[k] = rhs[k] - q[k];
            local_residual[0] += r[k] * r[k];
            if (r[k] != 0.0) local_residual[1] = 1.0;
        }
    }
    double global_residual[2] = {0.0, 0.0};
    global_sum_pair(domain, local_residual, global_residual);
    const double squared_norm = global_residual[0];
    if (!std::isfinite(squared_norm) || squared_norm < 0.0) {
        throw std::runtime_error("MPI PCG breakdown: non-finite true residual");
    }
    result.final_residual_norm = std::sqrt(squared_norm);
    result.relative_residual = result.final_residual_norm / initial_norm;
    if (verify_exact) {
        if (global_residual[1] != 0.0) {
            throw std::runtime_error("MPI PCG breakdown: zero rho with nonzero true residual");
        }
        result.converged = true;
        result.stop_reason = StopReason::ExactSolution;
    }
    return result;
}

PCGResult solve_pcg_mpi(const MpiPoissonSystem& system,
                        const PCGOptions& options) {
    return solve_pcg_mpi(system, system.rhs(), options);
}

}
