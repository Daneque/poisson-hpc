#include "pcg_omp.hpp"
#include "operator_omp.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace poisson {
namespace {

double validate_rhs_and_norm(const PoissonSystem& system,
                             const std::vector<double>& rhs) {
    if (rhs.size() != system.vector_size()) {
        throw std::invalid_argument("OpenMP PCG: incorrect RHS size");
    }
    double squared_norm = 0.0;
    for (int j = 0; j <= system.n(); ++j) {
        const std::size_t row = static_cast<std::size_t>(j) * system.stride();
        for (int i = 0; i <= system.m(); ++i) {
            const double value = rhs[row + static_cast<std::size_t>(i)];
            if (!std::isfinite(value)) {
                throw std::invalid_argument("OpenMP PCG: RHS has non-finite values");
            }
            if (i == 0 || j == 0 || i == system.m() || j == system.n()) {
                if (value != 0.0) {
                    throw std::invalid_argument("OpenMP PCG: RHS boundary must be zero");
                }
            } else {
                squared_norm += value * value;
            }
        }
    }
    if (!std::isfinite(squared_norm)) {
        throw std::invalid_argument("OpenMP PCG: RHS norm overflow");
    }
    return std::sqrt(squared_norm);
}

} // namespace

PCGResult solve_pcg_omp(const PoissonSystem& system,
                        const std::vector<double>& rhs,
                        const PCGOptions& options) {
    if (!(options.update_tolerance > 0.0) ||
        !std::isfinite(options.update_tolerance) ||
        options.max_iterations == 0) {
        throw std::invalid_argument("OpenMP PCG: invalid options");
    }

    const double initial_norm = validate_rhs_and_norm(system, rhs);
    PCGResult result;
    result.solution.assign(system.vector_size(), 0.0);
    result.initial_residual_norm = initial_norm;
    const std::size_t unknowns =
        static_cast<std::size_t>(system.m() - 1) * (system.n() - 1);
    result.iteration_limit = std::min(options.max_iterations, unknowns);
    const double cell_area =
        1.0 / std::sqrt(system.inv_hx2() * system.inv_hy2());

    if (initial_norm == 0.0) {
        if (std::any_of(rhs.begin(), rhs.end(), [](double v) { return v != 0.0; })) {
            throw std::runtime_error("OpenMP PCG breakdown: initial residual norm underflow");
        }
        result.converged = true;
        result.stop_reason = StopReason::ExactSolution;
        return result;
    }

    // Boundary positions are initialized to zero and remain zero.
    // Input and output buffers remain separate for every stencil evaluation.
    std::vector<double> r(rhs);
    std::vector<double> z(system.vector_size(), 0.0);
    std::vector<double> p(system.vector_size(), 0.0);
    std::vector<double> q(system.vector_size(), 0.0);

    const auto& inv_diag = system.inverse_diagonal();
    const std::size_t stride = system.stride();

    double rho = 0.0;
    double next_rho = 0.0;
    double curvature = 0.0;
    double update_squared = 0.0;
    double true_squared = 0.0;
    double alpha = 0.0;
    double beta = 0.0;

    bool stop = false;
    bool need_final_residual = false;
    bool verify_exact = false;
    int true_nonzero = 0;
    int breakdown = 0;

    // Only ONE OpenMP team for the entire iterative solve.
    // Worksharing constructs have implicit barriers unless stated otherwise.
    #pragma omp parallel default(none) \
        shared(system, rhs, options, result, r, z, p, q, inv_diag, stride, \
               initial_norm, cell_area, rho, next_rho, curvature, update_squared, \
               true_squared, alpha, beta, stop, \
               need_final_residual, verify_exact, true_nonzero, breakdown)
    {
        // Initialization: z = M^-1*r, p=z, rho=r^T*z (one fused pass).
        #pragma omp for schedule(static) reduction(+:rho)
        for (int j = 1; j < system.n(); ++j) {
            const std::size_t row = static_cast<std::size_t>(j) * stride;
            for (int i = 1; i < system.m(); ++i) {
                const std::size_t k = row + static_cast<std::size_t>(i);
                z[k] = inv_diag[k] * r[k];
                p[k] = z[k];
                rho += r[k] * z[k];
            }
        }
        #pragma omp single
        {
            if (!(rho > 0.0) || !std::isfinite(rho)) {
                breakdown = 1;
                stop = true;
            }
        }

        while (!stop) {
            #pragma omp single
            { curvature = 0.0; }

            // q=A*p and curvature=p^T*q in a SINGLE memory traversal.
            apply_operator_and_dot_omp_for(system, p, q, curvature);

            #pragma omp single
            {
                if (!(curvature > 0.0) || !std::isfinite(curvature)) {
                    breakdown = 2;
                    stop = true;
                } else {
                    alpha = rho / curvature;
                    if (!(alpha > 0.0) || !std::isfinite(alpha)) {
                        breakdown = 3;
                        stop = true;
                    }
                }
                update_squared = 0.0;
            }
            if (stop) break;

            // Fuse x/r updates with the weighted step norm.
            #pragma omp for schedule(static) reduction(+:update_squared)
            for (int j = 1; j < system.n(); ++j) {
                const std::size_t row = static_cast<std::size_t>(j) * stride;
                for (int i = 1; i < system.m(); ++i) {
                    const std::size_t k = row + static_cast<std::size_t>(i);
                    const double step = alpha * p[k];
                    result.solution[k] += step;
                    r[k] -= alpha * q[k];
                    update_squared += step * step;
                }
            }
            #pragma omp single
            {
                ++result.iterations;
                if (!std::isfinite(update_squared)) {
                    breakdown = 4;
                    stop = true;
                } else {
                    result.final_update_norm_e =
                        std::sqrt(cell_area * update_squared);
                    result.converged =
                        result.final_update_norm_e < options.update_tolerance;
                    if (result.converged) {
                        result.stop_reason = StopReason::UpdateTolerance;
                        stop = true;
                    }
                    // Do not stop on the cap until the new rho is checked.
                }
            }
            if (stop) break;

            #pragma omp single
            { next_rho = 0.0; }
            // z=M^-1*r and rho_next=r^T*z in one pass.
            #pragma omp for schedule(static) reduction(+:next_rho)
            for (int j = 1; j < system.n(); ++j) {
                const std::size_t row = static_cast<std::size_t>(j) * stride;
                for (int i = 1; i < system.m(); ++i) {
                    const std::size_t k = row + static_cast<std::size_t>(i);
                    z[k] = inv_diag[k] * r[k];
                    next_rho += r[k] * z[k];
                }
            }
            #pragma omp single
            {
                if (next_rho < 0.0 || !std::isfinite(next_rho)) {
                    breakdown = 6;
                    stop = true;
                } else if (next_rho == 0.0) {
                    verify_exact = true;
                    stop = true;
                } else if (result.iterations >= result.iteration_limit) {
                    stop = true;
                } else {
                    beta = next_rho / rho;
                    if (!(beta >= 0.0) || !std::isfinite(beta)) {
                        breakdown = 7;
                        stop = true;
                    } else {
                        rho = next_rho;
                    }
                }
            }
            if (stop) break;

            #pragma omp for schedule(static)
            for (int j = 1; j < system.n(); ++j) {
                const std::size_t row = static_cast<std::size_t>(j) * stride;
                for (int i = 1; i < system.m(); ++i) {
                    const std::size_t k = row + static_cast<std::size_t>(i);
                    p[k] = z[k] + beta * p[k];
                }
            }
        }

        // Reuse the usual exit diagnostic to verify a zero-rho candidate.
        // All threads take the same branch; no exceptions inside the team.
        #pragma omp single
        {
            need_final_residual = (breakdown == 0);
            true_squared = 0.0;
        }
        if (need_final_residual) {
            apply_operator_omp_for(system, result.solution, q);
            #pragma omp for schedule(static) reduction(+:true_squared) reduction(|:true_nonzero)
            for (int j = 1; j < system.n(); ++j) {
                const std::size_t row = static_cast<std::size_t>(j) * stride;
                for (int i = 1; i < system.m(); ++i) {
                    const std::size_t k = row + static_cast<std::size_t>(i);
                    const double delta = rhs[k] - q[k];
                    true_squared += delta * delta;
                    true_nonzero |= (delta != 0.0);
                }
            }
            #pragma omp single
            {
                if (!std::isfinite(true_squared)) {
                    breakdown = 8;
                } else {
                    result.final_residual_norm = std::sqrt(true_squared);
                    result.relative_residual =
                        result.final_residual_norm / initial_norm;
                    if (verify_exact) {
                        if (true_nonzero) {
                            breakdown = 9;
                        } else {
                            result.converged = true;
                            result.stop_reason = StopReason::ExactSolution;
                        }
                    }
                }
            }
        }
    } // single persistent parallel region

    // Throwing inside an OpenMP structured block would be unsafe.
    if (breakdown == 9) {
        throw std::runtime_error("OpenMP PCG breakdown: zero rho with nonzero true residual");
    }
    if (breakdown != 0) {
        throw std::runtime_error("OpenMP PCG breakdown at stage " +
                                 std::to_string(breakdown));
    }
    return result;
}

PCGResult solve_pcg_omp(const PoissonSystem& system,
                        const PCGOptions& options) {
    return solve_pcg_omp(system, system.rhs(), options);
}

} // namespace poisson
